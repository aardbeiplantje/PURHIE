#!/usr/bin/perl
# The revision tier's measurement (PLAN.md item 22, L4). Runs build/nemotron_revise_measure on each clip of the manifest (and,
# with --long, on the clips joined with half a second of silence, as one long-form clip), and scores the three texts it writes
# against the references: the live session's (the streaming tier alone), the merged one (live plus the revisions: what a client
# shows at the end) and the offline pass over the whole audio (the offline tier). Word error rates use tools/nemotron_check.py's
# normalisation (lower case, punctuation dropped except the apostrophe, "mr" read as "mister"). The churn is the share of the
# displayed words that a revision changed, summed over the revisions; the last column is the share of the live words the merge
# changed. The logs of the runs and the texts are kept in the output directory.
#
#   perl tools/nemotron_revise.pl [--bin FILE] [--every N] [--lookahead R]... [--long] <manifest.json> <model.gguf> <out-dir>
#
# --every is the revision interval in encoder frames (25: 2 s); --lookahead gives the live right context (0, 1, 6 or 13; the
# default 1, repeatable); --decoder is continuous (the revisions decode from the committed decoder's state, the default) or
# fresh (each revision starts its decoder at its window: the first attempt, kept for the comparison). Exit 0 when every run
# completes; the table is printed and written to <out-dir>/summary.txt.
use strict;
use warnings;
use File::Basename qw(dirname);
use File::Path qw(make_path);
use Getopt::Long qw(GetOptions);
use JSON::PP ();

my %opt = (bin => 'build/nemotron_revise_measure', every => 25, long => 0, decoder => 'continuous', lookahead => []);
GetOptions(\%opt, 'bin=s', 'every=i', 'long!', 'decoder=s', 'lookahead=i@') or die "usage: see the top of this file\n";
die "--decoder is continuous or fresh\n" unless $opt{decoder} eq 'continuous' || $opt{decoder} eq 'fresh';
my ($manifest_path, $gguf, $out) = @ARGV;
die "usage: perl tools/nemotron_revise.pl [--bin FILE] [--every N] [--decoder continuous|fresh] [--lookahead R]... [--long] <manifest.json> <model.gguf> <out-dir>\n"
    unless defined $out;
my @lookahead = @{ $opt{lookahead} } ? @{ $opt{lookahead} } : (1);
my $clips_dir = dirname($manifest_path);
my $manifest = do {
    open my $fh, '<:raw', $manifest_path or die "$manifest_path: $!\n";
    local $/;
    JSON::PP->new->utf8->decode(scalar <$fh>);
};
make_path($out);

# tools/nemotron_check.py's normalisation and word error rate
sub norm {
    my ($text) = @_;
    $text = lc $text;
    $text =~ s/mr\./mister/g;
    $text =~ s/mr /mister /g;
    $text =~ s/[^a-z' ]/ /g;
    my @words = map { s/^'+|'+$//gr } split ' ', $text;
    return map { $_ eq 'mr' ? 'mister' : $_ } grep { length } @words;
}

sub wer {
    my ($ref, $hyp) = @_;
    my @prev = (0 .. scalar @$hyp);
    my $row = 0;
    for my $r (@$ref) {
        $row++;
        my @cur = ($row);
        for my $j (1 .. scalar @$hyp) {
            my $sub = $prev[$j - 1] + ($r ne $hyp->[$j - 1] ? 1 : 0);
            my $ins = $prev[$j] + 1;
            my $del = $cur[$j - 1] + 1;
            my ($m) = sort { $a <=> $b } ($sub, $ins, $del);
            push @cur, $m;
        }
        @prev = @cur;
    }
    return $prev[-1] / (scalar(@$ref) || 1);
}

sub slurp {
    my ($path) = @_;
    open my $fh, '<:raw', $path or die "$path: $!\n";
    local $/;
    my $text = <$fh>;
    $text = '' unless defined $text;
    $text =~ s/\n\z//;
    return $text;
}

sub read_stats {
    my ($path) = @_;
    my %s;
    open my $fh, '<', $path or die "$path: $!\n";
    while (my $line = <$fh>) {
        chomp $line;
        my ($k, $v) = split ' ', $line, 2;
        $s{$k} = $v;
    }
    return \%s;
}

# one run of the measurement over wavs (joined with gap samples), named name, at lookahead la
sub measure {
    my ($name, $la, $gap, @wavs) = @_;
    my $prefix = "$out/$name.la$la.$opt{decoder}";
    my @cmd = ($opt{bin}, $gguf, $prefix, $la, $opt{every}, $gap, $opt{decoder}, @wavs);
    open my $pipe, '-|', @cmd or die "cannot run $opt{bin}: $!\n";
    my @log = <$pipe>;
    close $pipe or die "$opt{bin} failed on $name (lookahead $la): exit " . ($? >> 8) . "\n";
    open my $log_fh, '>', "$prefix.log" or die "$prefix.log: $!\n";
    print {$log_fh} @log;
    close $log_fh;
    my $stats = read_stats("$prefix.stats");
    return {
        seconds => $stats->{audio_seconds},
        live => slurp("$prefix.live.txt"),
        merged => slurp("$prefix.merged.txt"),
        offline => slurp("$prefix.offline.txt"),
        revisions => $stats->{revisions},
        revision_seconds => $stats->{revision_seconds},
        churn_changed => $stats->{changed_words},
        churn_displayed => $stats->{displayed_words},
        merge_changed => $stats->{live_changed_by_merge},
        live_words => $stats->{live_words},
    };
}

sub pct { sprintf '%5.1f%%', 100 * $_[0] }

my @report;
for my $la (@lookahead) {
    my (@rows, @refs, @wavs);
    for my $item (@$manifest) {
        my $wav = "$clips_dir/$item->{clip}.wav";
        my $ref = [norm($item->{reference})];
        my $got = measure($item->{clip}, $la, 0, $wav);
        push @rows, {
            clip => $item->{clip},
            seconds => $got->{seconds},
            live => wer($ref, [norm($got->{live})]),
            merged => wer($ref, [norm($got->{merged})]),
            offline => wer($ref, [norm($got->{offline})]),
            churn => $got->{churn_displayed} ? $got->{churn_changed} / $got->{churn_displayed} : 0,
            merge_changed => $got->{live_words} ? $got->{merge_changed} / $got->{live_words} : 0,
            revisions => $got->{revisions},
            revision_seconds => $got->{revision_seconds},
            churn_changed => $got->{churn_changed},
            churn_displayed => $got->{churn_displayed},
        };
        push @refs, $item->{reference};
        push @wavs, $wav;
    }
    my $mean = sub {
        my ($key) = @_;
        my $sum = 0;
        $sum += $_->{$key} for @rows;
        return $sum / @rows;
    };
    my $total_churn = 0;
    my $total_displayed = 0;
    $total_churn += $_->{churn_changed} for @rows;
    $total_displayed += $_->{churn_displayed} for @rows;

    my $text = sprintf "lookahead %d, %s decoder, revision every %d frames (%.1f s), window 13 s, frontier at the chunk boundary before the coverage\n",
        $la, $opt{decoder}, $opt{every}, $opt{every} * 0.08;
    $text .= sprintf "%-8s %7s %8s %8s %8s %9s %10s %5s %8s\n",
        'clip', 'seconds', 'live', 'merged', 'offline', 'churn', 'merge', 'revs', 'rev s';
    for my $r (@rows) {
        $text .= sprintf "%-8s %7.2f %8s %8s %8s %9s %10s %5d %8.2f\n",
            $r->{clip}, $r->{seconds}, pct($r->{live}), pct($r->{merged}), pct($r->{offline}),
            pct($r->{churn}), pct($r->{merge_changed}), $r->{revisions}, $r->{revision_seconds};
    }
    $text .= sprintf "%-8s %7s %8s %8s %8s %9s %10s\n", 'mean', '',
        pct($mean->('live')), pct($mean->('merged')), pct($mean->('offline')),
        pct($total_displayed ? $total_churn / $total_displayed : 0), '';

    if ($opt{long}) {
        my $gap = 8000;  # half a second of silence between the clips
        my $ref = join ' ', @refs;
        my $got = measure('long-form', $la, $gap, @wavs);
        my $r = [norm($ref)];
        $text .= sprintf "long-form: %.2f s, %d revisions (%.2f s), live %s, merged %s, offline %s, churn %s, merge %s\n",
            $got->{seconds}, $got->{revisions}, $got->{revision_seconds},
            pct(wer($r, [norm($got->{live})])), pct(wer($r, [norm($got->{merged})])), pct(wer($r, [norm($got->{offline})])),
            pct($got->{churn_displayed} ? $got->{churn_changed} / $got->{churn_displayed} : 0),
            pct($got->{live_words} ? $got->{merge_changed} / $got->{live_words} : 0);
    }
    push @report, $text;
}

my $summary = join "\n", @report;
open my $sum_fh, '>', "$out/summary.txt" or die "$out/summary.txt: $!\n";
print {$sum_fh} $summary;
close $sum_fh;
print $summary;

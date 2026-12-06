#!/usr/bin/perl
# cmp_qsa.pl <fork_dir> <engine_dir>
# QSA selection above the dense width. For each QSA layer, and each row t whose causal prefix is longer than the fork's
# selection width (t >= width): the fork's selected positions (indexer_top_k, width per row) against the engine's
# (qsa_sel_<L>.i32 with counts qsa_nsel_<L>.i32). Agreement = common / width; a row is exact when both sets are equal.
# For every position one side selects and the other does not, the fork's block score (indexer_score, block = position / 4)
# against the cut: the lowest score among the fork's selected positions. A small gap is a near-tie.
use strict;
use warnings;

my ($FD, $ED) = @ARGV;
die "usage: $0 <fork_dir> <engine_dir>\n" unless defined $ED;

sub read_file {
    my ($p) = @_;
    open my $fh, '<:raw', $p or die "$p: $!\n";
    local $/;
    my $d = <$fh>;
    close $fh;
    return $d;
}

sub index_rows {
    my ($dir) = @_;
    my %m;
    open my $f, '<', "$dir/index.tsv" or die "$dir/index.tsv: $!\n";
    my $h = <$f>;
    while (my $line = <$f>) {
        chomp $line;
        my @c = split /\t/, $line;
        $m{$c[1]} = { ne0 => $c[3], ne1 => $c[4], file => $c[7] };
    }
    close $f;
    return \%m;
}

my $fi = index_rows($FD);
my @layers = sort { $a <=> $b } map { /^indexer_top_k-(\d+)$/ ? $1 : () } keys %$fi;
die "no indexer_top_k in $FD\n" unless @layers;

my $STRIDE = undef;  # the engine's sel_stride (4 * top_blocks + 4), from its first file's size and the row count
printf "%-6s %6s %11s %10s %7s %9s %12s %12s %10s\n", 'layer', 'rows', 'agree mean', 'agree min', 'exact',
    'mismatch', 'gap max', 'gap median', 'thr median';
my (@all_gaps, $all_rows, $all_exact, $all_agree_sum);
$all_rows = $all_exact = $all_agree_sum = 0;
for my $L (@layers) {
    my $top = $fi->{"indexer_top_k-$L"};
    my $scr = $fi->{"indexer_score-$L"} or die "indexer_score-$L missing in $FD\n";
    my $width = $top->{ne0};
    my $n_tps = $top->{ne1};
    my $n_blocks = $scr->{ne0};
    my $tk = read_file("$FD/$top->{file}");
    my $sc = read_file("$FD/$scr->{file}");
    my $es = read_file("$ED/qsa_sel_$L.i32");
    my @nsel = unpack("l<*", read_file("$ED/qsa_nsel_$L.i32"));
    $STRIDE = int(length($es) / 4 / $n_tps);
    die "engine rows $#nsel+1 != $n_tps\n" unless @nsel == $n_tps;

    my ($rows, $agree_sum, $agree_min, $exact, $mism, $bad_future) = (0, 0, 1, 0, 0, 0);
    my (@gaps, @thrs, $nsel_min, $nsel_max);
    for my $t ($width .. $n_tps - 1) {
        my @F = unpack("l<$width", substr($tk, $t * $width * 4, $width * 4));
        my $n_e = $nsel[$t];
        $nsel_min = $n_e if !defined $nsel_min || $n_e < $nsel_min;
        $nsel_max = $n_e if !defined $nsel_max || $n_e > $nsel_max;
        my @E = unpack("l<$n_e", substr($es, $t * $STRIDE * 4, $n_e * 4));
        my %inF = map { $_ => 1 } @F;
        my %inE = map { $_ => 1 } @E;
        $bad_future += grep { $_ > $t } @F;

        my $common = scalar(grep { $inE{$_} } @F);
        my $ag = $common / $width;
        $rows++;
        $agree_sum += $ag;
        $agree_min = $ag if $ag < $agree_min;
        $exact++ if $common == $width && $n_e == $width;

        # the score of a position's block in this row
        my $score = sub {
            my ($p) = @_;
            return unpack("f<", substr($sc, ($t * $n_blocks + int($p / 4)) * 4, 4));
        };
        my @fs = map { $score->($_) } @F;
        my $thr = (sort { $a <=> $b } @fs)[0];
        push @thrs, $thr;
        my @mis = (grep({ !$inE{$_} } @F), grep({ !$inF{$_} } @E));
        if (@mis) {
            $mism++;
            push @gaps, map { abs($score->($_) - $thr) } @mis;
        }
    }
    my @sg = sort { $a <=> $b } @gaps;
    my @st = sort { $a <=> $b } @thrs;
    my $gmax = @sg ? $sg[-1] : 0;
    my $gmed = @sg ? $sg[int(@sg / 2)] : 0;
    my $tmed = @st ? $st[int(@st / 2)] : 0;
    printf "%-6d %6d %11.6f %10.6f %7d %9d %12.3e %12.3e %10.4f\n", $L, $rows,
        $rows ? $agree_sum / $rows : 0, $agree_min, $exact, $mism, $gmax, $gmed, $tmed;
    printf "       engine nsel in [%d, %d] (width %d, stride %d); fork selections naming positions after the row: %d\n",
        $nsel_min // -1, $nsel_max // -1, $width, $STRIDE, $bad_future;
    push @all_gaps, @gaps;
    $all_rows += $rows;
    $all_exact += $exact;
    $all_agree_sum += $agree_sum;
}
my @ag = sort { $a <=> $b } @all_gaps;
printf "all layers: %d rows, exact %d (%.4f), mean agreement %.6f; mismatched positions %d, gap max %.3e, median %.3e\n",
    $all_rows, $all_exact, $all_rows ? $all_exact / $all_rows : 0, $all_rows ? $all_agree_sum / $all_rows : 0,
    scalar(@ag), @ag ? $ag[-1] : 0, @ag ? $ag[int(@ag / 2)] : 0;

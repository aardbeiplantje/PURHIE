#!/usr/bin/perl
# cmp_resid.pl <dirA> <dirB>: two dumps of the same prompt (ref_dump acts). Per layer, the residual l_last-N: the cosine of
# the whole tensor, the worst position's cosine, the largest |a-b| relative to the tensor's rms. Then the last position's
# top-1 of result_output in each dump.
use strict;
use warnings;

my ($A, $B) = @ARGV;
die "usage: $0 <dirA> <dirB>\n" unless defined $B;

sub index_of {
    my ($dir) = @_;
    my %m;
    open my $f, '<', "$dir/index.tsv" or die "$dir/index.tsv: $!\n";
    my $h = <$f>;
    while (my $line = <$f>) {
        chomp $line;
        my @c = split /\t/, $line;
        $m{$c[1]} = { file => $c[7], ne0 => $c[3], ne1 => $c[4], ne2 => $c[5] };
    }
    close $f;
    return \%m;
}

sub slurp {
    my ($p) = @_;
    open my $fh, '<:raw', $p or die "$p: $!\n";
    local $/;
    my $d = <$fh>;
    close $fh;
    return [unpack('f*', $d)];
}

my $ia = index_of($A);
my $ib = index_of($B);
printf "%-12s %12s %14s %14s %16s\n", 'tensor', 'cos (all)', 'cos (worst t)', 'worst t', 'max|a-b|/rms';
for my $n (0 .. 39) {
    my $name = "l_last-$n";
    my $ea = $ia->{$name} or next;
    my $eb = $ib->{$name} or die "$name missing in $B\n";
    my $xa = slurp("$A/$ea->{file}");
    my $xb = slurp("$B/$eb->{file}");
    my $hcd = $ea->{ne0} * $ea->{ne1};  # [n_embd][n_hc] per position
    my $npos = $ea->{ne2};
    my ($dot, $na, $nb, $maxd) = (0, 0, 0, 0);
    my ($wc, $wt) = (1, -1);
    for my $t (0 .. $npos - 1) {
        my ($d, $sa, $sb) = (0, 0, 0);
        for my $i (0 .. $hcd - 1) {
            my $a = $xa->[$t * $hcd + $i];
            my $b = $xb->[$t * $hcd + $i];
            $d  += $a * $b;
            $sa += $a * $a;
            $sb += $b * $b;
            my $df = abs($a - $b);
            $maxd = $df if $df > $maxd;
        }
        my $c = ($sa * $sb > 0) ? $d / sqrt($sa * $sb) : 1;
        ($wc, $wt) = ($c, $t) if $c < $wc;
        $dot += $d;
        $na  += $sa;
        $nb  += $sb;
    }
    my $rms = sqrt($na / ($hcd * $npos));
    printf "%-12s %12.6f %14.6f %14d %16.3e\n", $name, $dot / sqrt($na * $nb), $wc, $wt, $maxd / $rms;
}

my $oa = index_of($A)->{result_output};
my $ob = index_of($B)->{result_output};
if ($oa && $ob) {
    my $xa = slurp("$A/$oa->{file}");
    my $xb = slurp("$B/$ob->{file}");
    my $ne0 = $oa->{ne0};
    my $last = ($oa->{ne1} - 1) * $ne0;
    my ($ia_, $ib_, $ma, $mb) = (0, 0, -1e30, -1e30);
    for my $i (0 .. $ne0 - 1) {
        if ($xa->[$last + $i] > $ma) { $ma = $xa->[$last + $i]; $ia_ = $i; }
        if ($xb->[$last + $i] > $mb) { $mb = $xb->[$last + $i]; $ib_ = $i; }
    }
    printf "last position top-1: A %d (%.4f), B %d (%.4f)%s\n", $ia_, $ma, $ib_, $mb, $ia_ == $ib_ ? '' : '  DIFFERENT';
}

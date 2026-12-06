#!/usr/bin/perl
# fork2qsa.pl <fork_dir> <out_dir>
# A fork dump's indexer_top_k-<L> (I32 [rows][width]) rewritten in the engine's layout (qsa_sel_<L>.i32 [rows][stride],
# zero-padded; qsa_nsel_<L>.i32 [rows]), so cmp_qsa.pl can compare two fork dumps the same way.
use strict;
use warnings;

my ($FD, $OUT) = @ARGV;
die "usage: $0 <fork_dir> <out_dir>\n" unless defined $OUT;
my $STRIDE = 4 * 512 + 4;  # the engine's sel_stride for indexer.top_k 2048

sub read_file {
    my ($p) = @_;
    open my $fh, '<:raw', $p or die "$p: $!\n";
    local $/;
    my $d = <$fh>;
    close $fh;
    return $d;
}

open my $f, '<', "$FD/index.tsv" or die "$FD/index.tsv: $!\n";
my $h = <$f>;
my @tops;
while (my $line = <$f>) {
    chomp $line;
    my @c = split /\t/, $line;
    push @tops, { name => $c[1], ne0 => $c[3], ne1 => $c[4], file => $c[7] } if $c[1] =~ /^indexer_top_k-\d+$/;
}
close $f;
die "no indexer_top_k in $FD\n" unless @tops;

for my $e (@tops) {
    my ($L) = $e->{name} =~ /-(\d+)$/;
    my $width = $e->{ne0};
    my $rows = $e->{ne1};
    die "width $width > stride $STRIDE\n" if $width > $STRIDE;
    my $data = read_file("$FD/$e->{file}");
    die "$e->{file}: size mismatch\n" unless length($data) == $rows * $width * 4;
    my $pad = pack('l<', 0) x ($STRIDE - $width);
    my $sel = '';
    for my $t (0 .. $rows - 1) {
        $sel .= substr($data, $t * $width * 4, $width * 4) . $pad;
    }
    my $nsel = pack('l<', $width) x $rows;
    for my $pair (["qsa_sel_$L.i32", $sel], ["qsa_nsel_$L.i32", $nsel]) {
        open my $o, '>:raw', "$OUT/$pair->[0]" or die "$OUT/$pair->[0]: $!\n";
        print $o $pair->[1];
        close $o;
    }
    print "layer $L: $rows rows, width $width\n";
}

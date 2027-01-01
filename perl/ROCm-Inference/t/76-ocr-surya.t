use strict;
use warnings;
use Test::More;

use ROCm::Inference;

# Surya on the GPU: pictures read one after the other by one loaded model give what each gives on a fresh one (no picture's
# text in the next one's). ROCM_INFERENCE_TEST_SURYA: the GGUF (its mmproj beside it); ROCM_INFERENCE_TEST_PICTURES: two or
# more pictures of text, separated by colons.
my ($gguf, $list) = @ENV{qw(ROCM_INFERENCE_TEST_SURYA ROCM_INFERENCE_TEST_PICTURES)};
my @files = grep { -f $_ } split /:/, $list // '';
plan skip_all => 'set ROCM_INFERENCE_TEST_SURYA and ROCM_INFERENCE_TEST_PICTURES (two or more) to run'
    unless $gguf && -f $gguf && @files >= 2;

sub picture {
    my ($p) = @_;
    open my $fh, '<:raw', $p or die "$p: $!";
    my $b = do { local $/; <$fh> };
    close $fh or die "$p: $!";
    return $b;
}
sub answer {
    my ($o, $p, $polls) = @_;
    $o->start(picture($p)) or die 'busy';
    if ($polls) {  # cancelled part way
        $o->poll for 1 .. $polls;
        $o->cancel;
        eval { $o->take };
        return;
    }
    1 while $o->poll == 0;
    my $raw = $o->take;
    return (ROCm::Inference::OCRChat::to_text($raw), $o->stats->{prompt});
}

my %fresh;
$fresh{$_} = [ answer(ROCm::Inference::OCRChat->new($gguf), $_) ] for @files;
isnt($fresh{ $files[0] }[0], $fresh{ $files[1] }[0], 'the pictures have different texts');
my $o = ROCm::Inference::OCRChat->new($gguf);
for my $p (@files, $files[0]) {
    my ($text, $prompt) = answer($o, $p);
    (my $name = $p) =~ s{.*/}{};
    is($text, $fresh{$p}[0], "$name after the others: its own text (" . length($text) . ' characters)');
    is($prompt, $fresh{$p}[1], 'and its own prompt length');
}
is($o->finish, 'stop', 'the last text is whole');
$o->start(picture($files[0]), max_tokens => 16) or die 'busy';
1 while $o->poll == 0;
$o->take;
is($o->finish, 'length', 'cut at max_tokens: finish says so');
answer($o, $files[1], 3);
is((answer($o, $files[0]))[0], $fresh{ $files[0] }[0], 'after a cancelled picture: its own text');
done_testing;

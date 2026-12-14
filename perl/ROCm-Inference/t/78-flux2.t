# FLUX.2 klein 4B (text to image, PLAN.md item 3): the PNG of an image at 256 x 256 with four steps, the same seed the same bytes,
# another seed another image, the sizes refused when they are not multiples of 16 from 64. Env-gated: ROCM_INFERENCE_TEST_FLUX2 names a
# directory with transformer.safetensors (the klein transformer), vae.safetensors (flux2-vae), text_encoder.safetensors (Qwen3-4B) and
# tokenizer/tokenizer.json (the klein repository's files; see ROCm::Inference::Flux2).
use strict;
use warnings;
use Test::More;
use ROCm::Inference;

my $dir = $ENV{ROCM_INFERENCE_TEST_FLUX2};
plan skip_all => 'set ROCM_INFERENCE_TEST_FLUX2 to the FLUX.2 klein directory to run the FLUX.2 test'
    unless $dir && -d $dir;

my $img = ROCm::Inference::Flux2->new($dir);
my $prompt = 'a red lego minifigure holding a sign that says HELLO';
my $png = $img->generate($prompt, size => '256x256', seed => 0);
is(substr($png, 0, 8), "\x89PNG\r\n\x1a\n", 'the PNG signature');
is(substr($png, 12, 4), 'IHDR', 'the header chunk');
is(unpack('N', substr($png, 16, 4)), 256, 'the width');
is(unpack('N', substr($png, 20, 4)), 256, 'the height');
my $again = $img->generate($prompt, size => '256x256', seed => 0);
is($again, $png, 'the same seed, the same bytes');
my $other = $img->generate($prompt, size => '256x256', seed => 1);
isnt($other, $png, 'another seed, another image');
eval { $img->generate($prompt, size => '100x100') };
like($@, qr/multiples of 16/, 'a size that is not a multiple of 16 is refused');
eval { $img->generate($prompt, size => '256x256', steps => 0) };
like($@, qr/steps: 1 to 50/, 'zero steps are refused');

# the run in pieces (part: the server's share of the device): one block or decode stage a piece (a budget of 1 ms), the same bytes
my $job = $img->job($prompt, size => '256x256', seed => 0);
my ($pieces, $up, $last, $before) = (0, 1, -1, 100);
while (1) {
    my $ready = $job->part(1);
    ++$pieces;
    my $p = $job->percent;
    $before = $last;
    $up = 0 if $p < $last;
    $last = $p;
    last if $ready || $pieces > 1000;
}
is($pieces, 4 * 25 + 18, "in pieces: $pieces of them (the 25 blocks of each of the four steps, the decode's 18 stages)");
ok($up, 'the percent only goes up');
cmp_ok($before, '<', 100, "before the last piece: $before%");
is($last, 100, 'decoded: 100%');
is($job->png, $png, 'the pieces give the same bytes as whole steps');
is($job->percent, 100, 'taken: 100%');
eval { $job->part(1) };
like($@, qr/taken already/, 'no piece after the image is taken');
my $mix = $img->job($prompt, size => '256x256', seed => 0);
$mix->part(1);  # (a block of the first step, then its rest)
$mix->step;
$mix->part(1);
$mix->step while $mix->done < $mix->steps;
$mix->part(1);  # (a stage of the decode, then its rest in png)
is($mix->png, $png, 'pieces and whole steps mixed: the same bytes');

done_testing;

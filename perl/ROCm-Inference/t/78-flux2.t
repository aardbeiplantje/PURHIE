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

done_testing;

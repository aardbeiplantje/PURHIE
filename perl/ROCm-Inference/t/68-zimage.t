# Z-Image-Turbo (text to image, PLAN.md Z-Image): the PNG of an image at 256 x 256, the same seed the same bytes, another seed
# another image; the job by stages gives the same PNG as generate, and its progress guards. Env-gated: ROCM_INFERENCE_TEST_ZIMAGE
# names a directory in ComfyUI's layout (diffusion_models/, vae/, text_encoders/qwen_3_4b.safetensors);
# ROCM_INFERENCE_TEST_ZIMAGE_TOKENIZER names the Qwen3 tokenizer.json (ComfyUI ships none).
use strict;
use warnings;
use Test::More;
use ROCm::Inference;

my $dir = $ENV{ROCM_INFERENCE_TEST_ZIMAGE};
my $tok = $ENV{ROCM_INFERENCE_TEST_ZIMAGE_TOKENIZER};
plan skip_all => 'set ROCM_INFERENCE_TEST_ZIMAGE and ROCM_INFERENCE_TEST_ZIMAGE_TOKENIZER to run the Z-Image test'
    unless $dir && -d $dir && $tok && -f $tok;

my $img = ROCm::Inference::ZImage->new($dir, tokenizer => $tok);
my $prompt = 'a red square on a blue background';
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

# the job by stages (the server's image jobs): the same PNG as generate with the same arguments, the progress counts the steps
my $job = $img->job($prompt, size => '256x256', seed => 0, steps => 4);
is($job->steps, 4, 'the job has its steps');
is($job->done, 0, 'no step has run yet');
eval { $job->png };
like($@, qr/have not all run/, 'the image before the steps is refused');
$job->step while $job->done < $job->steps;
is($job->done, 4, 'every step has run');
eval { $job->step };
like($@, qr/every step has run/, 'a step after the last is refused');
is($job->percent, 95, 'the percent once the steps have run');
my $job_png = $job->png;
is($job->percent, 100, 'the percent once the image is taken');
eval { $job->png };
like($@, qr/taken already/, 'the image is taken once');
is($job_png, $img->generate($prompt, size => '256x256', seed => 0, steps => 4), 'the job PNG is the generate PNG');

# the run in pieces (part: the server's share of the device): one block or decode stage a piece (a budget of 1 ms), the same bytes
my $pjob = $img->job($prompt, size => '256x256', seed => 0, steps => 4);
my ($pieces, $up, $last, $before) = (0, 1, -1, 100);
while (1) {
    my $ready = $pjob->part(1);
    ++$pieces;
    my $p = $pjob->percent;
    $before = $last;
    $up = 0 if $p < $last;
    $last = $p;
    last if $ready || $pieces > 1000;
}
is($pieces, 4 * 34 + 18, "in pieces: $pieces of them (the 34 blocks of each of the four steps, the decode's 18 stages)");
ok($up, 'the percent only goes up');
cmp_ok($before, '<', 100, "before the last piece: $before%");
is($last, 100, 'decoded: 100%');
is($pjob->png, $job_png, 'the pieces give the same bytes as whole steps');
eval { $pjob->part(1) };
like($@, qr/taken already/, 'no piece after the image is taken');
my $mix = $img->job($prompt, size => '256x256', seed => 0, steps => 4);
$mix->part(1);  # (a block of the first step, then its rest)
$mix->step;
$mix->part(1);
$mix->step while $mix->done < $mix->steps;
$mix->part(1);  # (a stage of the decode, then its rest in png)
is($mix->png, $job_png, 'pieces and whole steps mixed: the same bytes');

done_testing;

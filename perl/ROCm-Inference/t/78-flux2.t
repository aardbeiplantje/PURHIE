# FLUX.2 klein 4B (text to image, PLAN.md item 3): the PNG of an image at 256 x 256 with four steps, the same seed the same bytes,
# another seed another image, the sizes refused when they are not multiples of 16 from 64. Env-gated: ROCM_INFERENCE_TEST_FLUX2 names a
# directory with transformer.safetensors (the klein transformer), vae.safetensors (flux2-vae), text_encoder.safetensors (Qwen3-4B) and
# tokenizer/tokenizer.json (the klein repository's files; see ROCm::Inference::Flux2). ROCM_INFERENCE_TEST_FLUX2_EDIT names a PNG
# picture for the edit (the edit tests at the end).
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

# the edit (PLAN.md item 18): a picture edited by the prompt. ROCM_INFERENCE_TEST_FLUX2_EDIT names a PNG (the oracle's reference,
# /data/flux2-edit-ref/a/ref.png, is 300 x 200). With no size the output is the picture's edit size (288 x 192); with a size it keeps the
# picture's shape at that many pixels. The same seed gives the same bytes, the pieces the whole steps' bytes.
sub run_whole {
    my ($job) = @_;
    $job->step while $job->done < $job->steps;
    return $job->png;
}
SKIP: {
    my $edit_file = $ENV{ROCM_INFERENCE_TEST_FLUX2_EDIT};
    skip 'set ROCM_INFERENCE_TEST_FLUX2_EDIT to a PNG picture (e.g. /data/flux2-edit-ref/a/ref.png) for the edit test', 9
        unless $edit_file && -f $edit_file;  # (9 tests)
    open my $fh, '<:raw', $edit_file or die "$edit_file: $!";
    my $picture = do { local $/; <$fh> };
    close $fh;
    my $whole = run_whole($img->edit_job($prompt, picture => $picture, seed => 0));
    is(unpack('N', substr($whole, 16, 4)), 288, 'the edit: the default size is the picture\'s edit size (width 288)');
    is(unpack('N', substr($whole, 20, 4)), 192, 'the edit: height 192');
    is(run_whole($img->edit_job($prompt, picture => $picture, seed => 0)), $whole, 'the edit: the same seed, the same bytes');
    my $sized = $img->edit_job($prompt, picture => $picture, size => '256x256', seed => 0);
    my ($sw, $sh) = ($sized->{width}, $sized->{height});
    ok($sw % 16 == 0 && $sh % 16 == 0 && abs($sw * $sh - 65536) < 0.1 * 65536 && abs($sw / $sh - 1.5) < 0.04 * 1.5,
       "the edit with a size: the picture's shape at 256 x 256 pixels, ${sw}x$sh");
    my $edit = $img->edit_job($prompt, picture => $picture, seed => 0);
    my $pieces = 0;
    ++$pieces until $edit->part(1) || $pieces > 100000;
    ok($pieces > 1, "the edit in pieces: $pieces of them");
    is($edit->png, $whole, 'the edit in pieces gives the whole steps\' bytes');
    eval { $img->edit_job($prompt, picture => 'not a picture', seed => 0) };
    like($@, qr/cannot decode the image/, 'the edit: bytes that are not a picture are refused');
    eval { $img->edit_job($prompt, picture => $picture, size => '100x100') };
    like($@, qr/multiples of 16/, 'the edit: a size that is not a multiple of 16 is refused');
    eval { $img->edit_job($prompt, seed => 0) };
    like($@, qr/no picture/, 'the edit: a picture is needed');
}

done_testing;

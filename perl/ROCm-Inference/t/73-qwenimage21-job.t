# Qwen-Image 2.1 by stages (ROCm::Inference::QwenImage21->job, the server's image jobs): the job's PNG is the background thread's
# (generate), by whole steps, in pieces (part: the server's share of the device) and in a mix; the progress only goes up; the guards
# (a step after the last, the image before the steps, the image taken once). Also an edit's job against the thread's edit. Needs the
# ComfyUI models directory (ROCM_INFERENCE_TEST_QWENIMAGE21=DIR, as t/73: diffusion_models/, text_encoders/ with tokenizer.json, vae/);
# about a minute (the model's registration, small images of 2 steps at 256 x 256).
use strict;
use warnings;
use Test::More;
use ROCm::Inference;

my $dir = $ENV{ROCM_INFERENCE_TEST_QWENIMAGE21};
plan skip_all => 'set ROCM_INFERENCE_TEST_QWENIMAGE21 (the --qwen-image directory) to run' unless $dir && -d $dir;

my $Q = ROCm::Inference::QwenImage21->new($dir);
my $prompt = 'a red cube on a wooden table, soft studio light';
my %o = (size => '256x256', steps => 2, seed => 5);
my $thread = $Q->generate($prompt, %o);
is(substr($thread, 0, 8), "\x89PNG\r\n\x1a\n", 'the thread: a PNG');

my $job = $Q->job($prompt, %o);
is($job->steps, 2, 'the job has its steps');
is($job->done, 0, 'no step has run yet');
is_deeply([ $job->size ], [ 256, 256 ], 'its size');
eval { $job->png };
like($@, qr/have not all run/, 'the image before the steps is refused');
$job->step while $job->done < $job->steps;
eval { $job->step };
like($@, qr/every step has run/, 'a step after the last is refused');
is($job->percent, 95, 'the percent once the steps have run');
is($job->png, $thread, "whole steps: the thread's bytes");
eval { $job->png };
like($@, qr/taken already/, 'the image is taken once');

# in pieces: one piece a call (a budget of 0 ms: the text prefix's blocks take less than 1 ms): the text encoder's 37 (its begin
# and its 36 layers), the prefix's 32 blocks, each step's 32, the decode's 22 stages
my $pj = $Q->job($prompt, %o);
my ($pieces, $up, $last, $before) = (0, 1, -1, 100);
while (1) {
    my $ready = $pj->part(0);
    ++$pieces;
    my $p = $pj->percent;
    $before = $last;
    $up = 0 if $p < $last;
    $last = $p;
    last if $ready || $pieces > 1000;
}
is($pieces, 37 + 32 + 2 * 32 + 22,
    "in pieces: $pieces of them (the text encoder's 37, the prefix's 32 blocks, the 32 of each of the two steps, the decode's 22 stages)");
ok($up, 'the percent only goes up');
cmp_ok($before, '<', 100, "before the last piece: $before%");
is($last, 100, 'decoded: 100%');
is($pj->png, $thread, "the pieces: the thread's bytes");
eval { $pj->part(0) };
like($@, qr/taken already/, 'no piece after the image is taken');
my $mix = $Q->job($prompt, %o);
$mix->part(0);  # (a piece of the text encoder, then its rest, the prefix and the first step)
$mix->step;
$mix->part(0);  # (a block of the second step, then its rest)
$mix->step;
$mix->part(0);  # (a stage of the decode, then its rest in png)
is($mix->png, $thread, "pieces and whole steps mixed: the thread's bytes");

# an edit: the image above as the picture, at a budget of 256 x 256 (the output keeps its square shape)
my $pic = $thread;  # (the image above as the picture)
$Q->start_edit('make the cube blue', $pic, resolution => 256, steps => 2, seed => 5) or die "an image is being made\n";
select undef, undef, undef, 0.2 while $Q->poll->{status} eq 'running';
my $edit = $Q->take;
my $ej = $Q->job('make the cube blue', %o, image => $pic);
is_deeply([ $ej->size ], [ 256, 256 ], "an edit's job: its picture's size");
# the condition's pieces: the vision tower's 28 (its begin, its 27 blocks), the text encoder's 37, the VAE encoder's 18 (its begin,
# its 17 stages)
($pieces, $up, $last) = (0, 1, -1);
while (1) {
    my $ready = $ej->part(0);
    ++$pieces;
    my $p = $ej->percent;
    $up = 0 if $p < $last;
    $last = $p;
    last if $ready || $pieces > 1000;
}
is($pieces, 28 + 37 + 18 + 32 + 2 * 32 + 22, "an edit in pieces: $pieces of them (the condition's 83, then as above)");
ok($up, "an edit's percent only goes up");
is($ej->png, $edit, "an edit's job in pieces: the thread's bytes");

done_testing;

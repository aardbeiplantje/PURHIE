use strict;
use warnings;
use utf8;
use Test::More;

use ROCm::Inference qw(:all);

# Batched decoding of streams (step_streams: one forward pass for the streams of several sequences), each stream
# against its prompt generated alone. The prompts differ in length, so the rows sit at different positions; on a QSA
# model (qwen4exp) the longest prompt also takes the sparse selection, which batched decoding used to refuse.
# Needs a GPU and a model: ROCM_INFERENCE_TEST_MODEL=<gguf>
my $path = $ENV{ROCM_INFERENCE_TEST_MODEL};
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL to a GGUF model to run' unless $path && -f $path;

my $m = load_model($path);
kv_cache_init($m, 2048);

my %g = (max_new_tokens => 12, temperature => 0, ignore_eog => 1);
my @texts = (
    'The capital of France is',
    'Water boils at',
    'The secret code is 7419. ' . ('The sky is blue and the grass is green. ' x 12) . 'What is the secret code?',
);
my @p = map { tokenize($m, $_) } @texts;

my @alone = map { reset($m); (generate($m, $_, \%g))[0] } @p;
ok(scalar(grep { @$_ } @alone) == @p, 'each prompt generates alone');

my @seqs = map { seq_new($m) } 1 .. @p;
my @st;
for my $i (0 .. $#p) {
    seq_select($m, $seqs[$i]);
    reset($m);
    push @st, stream_begin($m, $p[$i], \%g);
}

my @t = map { [] } @p;
for (my $going = 1; $going;) {
    my @r = step_streams(@st);
    $going = 0;
    for my $i (0 .. $#p) {
        push @{ $t[$i] }, $r[$i][0] if $r[$i][0] >= 0;
        $going ||= $r[$i][2];
    }
}
is("@{ $t[$_] }", "@{ $alone[$_] }", "step_streams: stream $_ (prompt of " . @{ $p[$_] } . " tokens) = generate")
    for 0 .. $#p;

$_->free for @st;
seq_free($m, $_) for @seqs;

done_testing;

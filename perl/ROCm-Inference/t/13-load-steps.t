use strict;
use warnings;
use Test::More;

use ROCm::Inference qw(:all);
use Time::HiRes ();

# A load in steps (load_begin, step, progress, finish) gives the model load_model gives: the same greedy reply. Also: a
# step's budget holds (INFERENCE_LOAD_SLOW_MS makes each 16 MB piece last 20 ms, as a cold disk might), finish before the
# last step, a prefetch (no model), a load dropped unfinished, and the errors.
my $path = $ENV{ROCM_INFERENCE_TEST_MODEL};
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL to a GGUF model to run' unless $path && -f $path;

sub reply {
    my ($m) = @_;
    kv_cache_init($m, 1024);
    my ($o) = generate($m, tokenize($m, 'The capital of France is'), { max_new_tokens => 8, temperature => 0, ignore_eog => 1 });
    return detokenize($m, $o);
}

my $want = reply(load_model($path));

# 1. Read in steps, then finished: the same reply
{
    my $l = load_begin($path);
    isa_ok($l, 'ROCm::Inference::Load');
    my ($steps, $last) = (0, 0);
    my $ok = 1;
    until ($l->step(5)) {
        ++$steps;
        my $p = $l->progress;
        $ok = 0 if $p < $last || $p > 1;
        $last = $p;
        last if $steps > 100000;
    }
    ok($ok, "progress goes up, within 0 to 1 ($steps steps before the last)");
    is($l->progress, 1, 'all read: progress 1');
    is($l->step(5), 1, 'a step after the end: all read');
    my $m = $l->finish;
    isa_ok($m, 'ROCm::Inference::Model');
    is(reply($m), $want, "the same reply as load_model's: $want");
    ok(!eval { $l->finish; 1 }, 'finish again dies');
    like($@, qr/finished already/, 'and says why');
}

# 2. A step holds about its budget: each piece 20 ms, a budget of 30 ms reads two pieces (and stops after the one that passed it)
{
    local $ENV{INFERENCE_LOAD_SLOW_MS} = 20;
    my $l = load_begin($path);
    my $t0 = Time::HiRes::time();
    is($l->step(30), 0, 'with slow pieces: one step does not read it all');
    my $ms = 1000 * (Time::HiRes::time() - $t0);
    cmp_ok($ms, '<', 80, sprintf('the step took about its budget (%.0f ms for 30)', $ms));
    my $p = $l->progress;
    ok($p > 0 && $p < 1, sprintf('progress after it: %.3f', $p));
    # 3. finish before the last step: the load reads the rest itself
    local $ENV{INFERENCE_LOAD_SLOW_MS} = 0;
    is(reply($l->finish), $want, 'finish before the last step: the same reply');
}

# 4. A prefetch: read in, no model
{
    my $f = prefetch_begin($path);
    isa_ok($f, 'ROCm::Inference::Load');
    1 until $f->step(50);
    is($f->progress, 1, 'a prefetch reads the whole file');
    ok(!eval { $f->finish; 1 }, 'a prefetch has no model to finish');
    like($@, qr/a prefetch loads no model/, 'and says so');
}

# 5. A load dropped before finish: its mapping closed, and the next load is fine
{
    my $l = load_begin($path);
    $l->step(5);
    undef $l;
    is(reply(load_model($path)), $want, 'a load dropped unfinished: a later load_model is fine');
}

# 6. Errors
ok(!eval { load_begin('/nonexistent.gguf'); 1 }, 'load_begin of a missing file dies');
ok(!eval { prefetch_begin('/nonexistent.gguf'); 1 }, 'prefetch_begin of a missing file dies');
like($@, qr{/nonexistent\.gguf}, 'naming the file');
ok(!eval { ROCm::Inference::Load::step(bless(\(my $x = 0), 'Other'), 5); 1 }, 'step on something else dies');

done_testing;

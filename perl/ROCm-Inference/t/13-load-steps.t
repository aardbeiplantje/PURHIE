use strict;
use warnings;
use Test::More;

use ROCm::Inference qw(:all);
use IO::Select ();
use Time::HiRes ();

# A load in steps (load_begin, step, fd, progress, finish) gives the model load_model gives: the same greedy reply. Both
# ways of reading: on io_uring (the default: a step takes the pieces done and sends the next, fd is readable when some
# are done) and on this thread (INFERENCE_LOAD_URING=0: fd -1, a step reads for its budget). Also: slow pieces
# (INFERENCE_LOAD_SLOW_MS: each 16 MB piece at least 20 ms, as a cold disk might), finish before the last step, a
# prefetch (no model), a load dropped unfinished, and the errors.
my $path = $ENV{ROCM_INFERENCE_TEST_MODEL};
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL to a GGUF model to run' unless $path && -f $path;

sub reply {
    my ($m) = @_;
    kv_cache_init($m, 1024);
    my ($o) = generate($m, tokenize($m, 'The capital of France is'), { max_new_tokens => 8, temperature => 0, ignore_eog => 1 });
    return detokenize($m, $o);
}

# all of it read: on the ring, waiting on its descriptor between the steps
sub read_all {
    my ($l) = @_;
    my $steps = 0;
    my ($ok, $last) = (1, 0);
    until ($l->step(5)) {
        ++$steps;
        my $p = $l->progress;
        $ok = 0 if $p < $last || $p > 1;
        $last = $p;
        IO::Select->new($l->fd)->can_read(1) if $l->fd >= 0;
        last if $steps > 100000;
    }
    return ($ok, $steps);
}

my $want = reply(load_model($path));
my $uring = do { my $l = load_begin($path); $l->fd >= 0 };
diag('no io_uring here: only the reading on this thread is checked') unless $uring;

for my $way ($uring ? ('io_uring') : (), 'this thread') {
    local $ENV{INFERENCE_LOAD_URING} = $way eq 'io_uring' ? undef : 0;
    delete $ENV{INFERENCE_LOAD_URING} if $way eq 'io_uring';

    # 1. Read in steps, then finished: the same reply
    {
        my $l = load_begin($path);
        isa_ok($l, 'ROCm::Inference::Load');
        if ($way eq 'io_uring') { cmp_ok($l->fd, '>=', 0, "$way: a descriptor to wait on") }
        else { is($l->fd, -1, "$way: no descriptor") }
        my ($ok, $steps) = read_all($l);
        ok($ok, "$way: progress goes up, within 0 to 1 ($steps steps before the last)");
        is($l->progress, 1, "$way: all read: progress 1");
        is($l->step(5), 1, "$way: a step after the end: all read");
        is($l->fd, -1, "$way: and no descriptor after it");
        # (the part read in small pages: 0, or less than all of it once 128 MB was read with 2 MB pages refused)
        my $small = $l->small_pages;
        ok($small >= 0 && $small < $l->bytes, "$way: read in small pages: $small of " . $l->bytes . ' bytes');
        my $m = $l->finish;
        isa_ok($m, 'ROCm::Inference::Model');
        is(reply($m), $want, "$way: the same reply as load_model's: $want");
        ok(!eval { $l->finish; 1 }, "$way: finish again dies");
        like($@, qr/finished already/, "$way: and says why");
    }

    # 1b. Read in single pages from the start (INFERENCE_LOAD_SMALL=1: what a load falls back to when the memory has no 2 MB
    # pages): all of it so, the same reply; also with slow pieces (a pause before each), dropped and finished early
    {
        local $ENV{INFERENCE_LOAD_SMALL} = 1;
        my $l = load_begin($path);
        my ($ok) = read_all($l);
        ok($ok && $l->progress == 1, "$way: in single pages: all read");
        is($l->small_pages, $l->bytes, "$way: in single pages: every byte of it");
        is(reply($l->finish), $want, "$way: in single pages: the same reply");
        {
            local $ENV{INFERENCE_LOAD_SLOW_MS} = 2;
            my $s = load_begin($path);
            $s->step(5) for 1 .. 3;
            undef $s;
            $s = load_begin($path);
            $s->step(5);
            local $ENV{INFERENCE_LOAD_SLOW_MS} = 0;
            $s->step(5);
            is(reply($s->finish), $want, "$way: in single pages, slowly, finished early: the same reply");
        }
    }

    # 2. Slow pieces (20 ms each): a step on the ring does not wait for them; one on this thread holds about its budget,
    # 30 ms reading two pieces (and stopping after the one that passed it)
    {
        local $ENV{INFERENCE_LOAD_SLOW_MS} = 20;
        my $l = load_begin($path);
        my $t0 = Time::HiRes::time();
        is($l->step(30), 0, "$way: with slow pieces: one step does not read it all");
        my $ms = 1000 * (Time::HiRes::time() - $t0);
        if ($way eq 'io_uring') {
            cmp_ok($ms, '<', 10, sprintf('%s: the step does not wait (%.1f ms)', $way, $ms));
            $t0 = Time::HiRes::time();
            ok(IO::Select->new($l->fd)->can_read(2), "$way: the descriptor turns readable");
            $ms = 1000 * (Time::HiRes::time() - $t0);
            cmp_ok($ms, '>=', 15, sprintf('%s: once the piece is done (%.0f ms)', $way, $ms));
            is($l->step(30), 0, "$way: the next step takes it");
        } else {
            cmp_ok($ms, '<', 80, sprintf('%s: the step took about its budget (%.0f ms for 30)', $way, $ms));
        }
        my $p = $l->progress;
        ok($p > 0 && $p < 1, sprintf('%s: progress after it: %.3f', $way, $p));
        # 3. finish before the last step: the load reads the rest itself (on the ring, once the piece in flight is back)
        $l->step(30);
        local $ENV{INFERENCE_LOAD_SLOW_MS} = 0;
        is(reply($l->finish), $want, "$way: finish before the last step: the same reply");
    }

    # 4. A prefetch: read in, no model
    {
        my $f = prefetch_begin($path);
        isa_ok($f, 'ROCm::Inference::Load');
        read_all($f);
        is($f->progress, 1, "$way: a prefetch reads the whole file");
        ok(!eval { $f->finish; 1 }, "$way: a prefetch has no model to finish");
        like($@, qr/a prefetch loads no model/, "$way: and says so");
    }

    # 5. A load dropped before finish (on the ring with pieces in flight): its mapping closed, and the next load is fine
    {
        my $l = load_begin($path);
        $l->step(5);
        undef $l;
        is(reply(load_model($path)), $want, "$way: a load dropped unfinished: a later load_model is fine");
    }
}

# 6. Errors
ok(!eval { load_begin('/nonexistent.gguf'); 1 }, 'load_begin of a missing file dies');
ok(!eval { prefetch_begin('/nonexistent.gguf'); 1 }, 'prefetch_begin of a missing file dies');
like($@, qr{/nonexistent\.gguf}, 'naming the file');
ok(!eval { ROCm::Inference::Load::step(bless(\(my $x = 0), 'Other'), 5); 1 }, 'step on something else dies');

done_testing;

use strict;
use warnings;
use Test::More;
use File::Temp qw(tempdir);
use ROCm::Inference qw(:all);

# The machine's health sampler (libinference's thread, see ARCHITECTURE.md): the XS passes its JSON on as bytes.
# No GPU, no model: the sampler reads the machine's sensors only. Memory only, and with a directory.

ok(defined &ROCm::Inference::health_start, 'health_start is defined');

# the functions are callable before a start: the activity is kept for the first sample, the readings are undef
my $none = health_now();
ok(!defined $none || !ref $none, 'health_now before a start: undef (or text), never a reference');
ok(eval { health_activity(''); 1 }, 'health_activity before a start does not die');

{
    my $started = eval { health_start(undef) };
    ok($started, 'memory-only start') or diag $@;
    SKIP: {
        skip "no sampler here: $@", 11 unless $started;
        my $now = health_now();
        ok(defined $now, 'health_now after a start');
        my $d = eval { ROCm::Inference::json_decode($now) };
        ok($d, 'health_now is JSON') or diag $@;
        is($d->{object}, 'health', 'object is health');
        is_deeply($d->{fields}, [qw(t cpu_c gpu_c soc_c power_w gpu_w cores_w gpu_busy gpu_mhz mem_mhz cpu_busy mem_avail
                                    mem_total gtt_used throttle ssd_c read_ms activity)], 'fields, in the contract order');
        is($d->{rate_hz}, 5, 'five readings a second');
        ok(ref $d->{now} eq 'ARRAY' && @{ $d->{now} } == @{ $d->{fields} }, 'one row of the fields');

        ok(!$d->{saving}, 'memory only: saving is false');
        ok(eval { health_activity('test model decode'); 1 }, 'health_activity while running');
        my $hist = eval { health_history(time - 60, time + 1, 0, 3000) };
        ok(defined $hist, 'health_history of the memory ring') or diag $@;
        my $hd = $hist ? ROCm::Inference::json_decode($hist) : {};
        is($hd->{object}, 'health.history', 'history object');
        my $cr = eval { health_crashes() };
        ok(defined $cr && ROCm::Inference::json_decode($cr)->{object} eq 'health.crashes', 'crashes object');
        health_stop();
    }
}

{
    my $dir = tempdir(CLEANUP => 1);
    my $started = eval { health_start($dir) };
    ok($started, 'start with a directory') or diag $@;
    SKIP: {
        skip "no sampler here: $@", 2 unless $started;
        my $d = ROCm::Inference::json_decode(health_now());
        ok($d->{saving}, 'with a directory: saving');
        is($d->{saving_note}, '', 'saving: no reason why not');
        health_stop();
    }
}

{
    my $bad = eval { ROCm::Inference::json_decode('{"a":'); 1 } ? '' : $@;
    like($bad, qr/json_decode/, 'json_decode of bad JSON dies (the parser the test reads with)');
}

done_testing;

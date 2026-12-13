use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use Time::HiRes qw(sleep);

# AudioLDM 2 by stages: ROCm::Inference::AudioLDM2->job (one sampler step at a time) gives the same WAV as the whole run, its guards
# hold, and the server's audio jobs (POST /v1/audio/jobs, its WAV at .../content) and the synchronous POST /v1/audio/generations give
# the same bytes. Needs the AudioLDM 2 directory (ROCM_INFERENCE_TEST_AUDIOLDM2: /data/audioldm2 here) and a minute: 1 s clips at 8
# steps, and a 5 s clip at 100 steps that is cancelled.
my $dir = $ENV{ROCM_INFERENCE_TEST_AUDIOLDM2};
plan skip_all => 'set ROCM_INFERENCE_TEST_AUDIOLDM2 to the AudioLDM 2 directory to run' unless $dir && -d $dir;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
require ROCm::Inference;
plan skip_all => 'the AudioLDM 2 module is not built' unless ROCm::Inference->can('_aud_gen_begin');
plan skip_all => 'the Minijinja module is not installed' unless ROCm::Inference::_require_minijinja();

my $prompt = 'ocean waves crashing on a beach';

# the stages against the whole run (the C API's aud_generate, the same arguments)
my $aud = ROCm::Inference::AudioLDM2->new($dir);
my $job = $aud->job($prompt, seconds => 1, steps => 8, seed => 0);
is($job->steps, 8, 'the job has its steps');
is($job->done, 0, 'no step has run yet');
ok(!eval { $job->wav; 1 } && $@ =~ /have not all run/, 'the WAV waits for every step');
my @pct = ($job->percent);
while ($job->done < $job->steps) {
    $job->step;
    push @pct, $job->percent;
}
my $increasing = 1;
for my $i (1 .. $#pct) { $increasing = 0 if $pct[$i] <= $pct[ $i - 1 ] }
ok($increasing, 'the percent rises with every step');
ok(!eval { $job->step; 1 } && $@ =~ /every step has run/, 'a step past the last one is refused');
my $wav = $job->wav;
is(length $wav, 44 + 2 * 16000, 'one second of mono 16-bit WAV');
is($job->percent, 100, 'the percent is 100 once the WAV is made');
is($job->wav, $wav, 'the WAV is made once');
my $whole = ROCm::Inference::speech_wav16(ROCm::Inference::_aud_generate($aud->{h}, $prompt, '', 1, 8, 3.5, 0), 16000);
is($wav, $whole, 'by stages = the whole run (the C API), byte for byte');

# the server: the audio jobs and the synchronous route
my $tmp = tempdir(CLEANUP => 1);
my $sock = "$tmp/aud.sock";
my $J = JSON::PP->new->utf8->canonical;

sub http {
    my ($method, $target, $data) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = defined $data ? $J->encode($data) : '';
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " . length($body) . "\r\n\r\n$body";
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = $head =~ m{^HTTP/1\.1 (\d+)};
    return ($status, $rest // '', $head);
}

my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--audioldm2', $dir, '--listen', $sock, '--nolog';
die "cannot start the server: $!" unless $pid;
for (1 .. 600) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server with --audioldm2 listens') or BAIL_OUT('no server');

my ($st, $body, $head) = http(GET => '/v1/version');
my $version = $J->decode($body);
ok($version->{features}{audio_jobs}, 'the version says the audio jobs are served');

($st, $body) = http(POST => '/v1/audio/jobs', { prompt => $prompt, seconds => 1, steps => 8, seed => 0 });
is($st, 202, 'an audio job is queued (202)') or diag $body;
my $made = $J->decode($body);
is($made->{object}, 'audio.job', 'its object is an audio job');
my $id = $made->{id};
my $state = $made->{status};
for (1 .. 240) {
    last if $state eq 'completed' || $state eq 'failed';
    sleep 0.5;
    ($st, $body) = http(GET => "/v1/audio/jobs/$id");
    $state = $J->decode($body)->{status};
}
is($state, 'completed', 'the job completes') or diag $body;

($st, $body, $head) = http(GET => "/v1/audio/jobs/$id/content");
is($st, 200, 'its WAV is served') or diag $body;
like($head, qr{Content-Type: audio/wav}i, 'as audio/wav');
is($body, $wav, 'the server WAV equals the stages WAV');

my $sync;
($st, $sync, $head) = http(POST => '/v1/audio/generations', { prompt => $prompt, seconds => 1, steps => 8, seed => 0 });
is($st, 200, 'the synchronous route answers the clip (200)') or diag $sync;
is($sync, $body, 'and its bytes are the job\'s');

($st, $body) = http(GET => "/v1/images/jobs/$id");
is($st, 404, 'an audio job is not an image job');

($st, $body) = http(POST => '/v1/audio/jobs', { prompt => $prompt, seconds => 11 });
is($st, 400, 'seconds over 10 are refused');

($st, $body) = http(POST => '/v1/audio/jobs', { prompt => $prompt, seconds => 5, steps => 100, seed => 1 });
my $long = $J->decode($body)->{id};
sleep 1;
($st, $body) = http(DELETE => "/v1/audio/jobs/$long");
is($st, 200, 'a running audio job is cancelled');
my $end = 'in_progress';
for (1 .. 40) {
    ($st, $body) = http(GET => "/v1/audio/jobs/$long");
    $end = $J->decode($body)->{status};
    last unless $end eq 'in_progress';
    sleep 0.25;
}
is($end, 'cancelled', 'it ends at its next step');

# a synchronous request whose client leaves takes its clip with it: the job (5 s at 100 steps, about 40 s) is cancelled at its next
# step, so the device is free in seconds, not after it. (A synchronous request answers 503 while another clip holds the device: the
# next one is sent again until it is taken.)
{
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $b = $J->encode({ prompt => $prompt, seconds => 5, steps => 100, seed => 2 });
    print $c "POST /v1/audio/generations HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " . length($b)
           . "\r\n\r\n$b";
    sleep 2;
    close $c;
    my $t0 = Time::HiRes::time();
    my ($s, $again);
    for (1 .. 160) {
        ($s, $again) = http(POST => '/v1/audio/generations', { prompt => $prompt, seconds => 1, steps => 8, seed => 0 });
        last unless $s == 503;
        sleep 0.25;
    }
    my $took = Time::HiRes::time() - $t0;
    is($s, 200, 'a synchronous clip after a client left its own (200)') or diag $again;
    is($again, $sync, 'and its bytes are the same as before');
    cmp_ok($took, '<', 20, 'it did not wait for the clip that was left') or diag sprintf '%.1f s', $took;
}

kill TERM => $pid;
close $srv;
done_testing;

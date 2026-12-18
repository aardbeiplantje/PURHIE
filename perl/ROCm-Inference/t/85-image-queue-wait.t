use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use Time::HiRes qw(sleep time);

# bin/rocm-inference-server --qwen-image DIR --image-queue-wait 2: a queued image job that waits longer than the limit ends as failed
# (it never ran), and a running job is not limited. Checked: a long job starts; a job queued behind it fails with the limit's message
# after about 2 s, while the long job keeps running; then the long job is cancelled by DELETE. Needs the ComfyUI models directory with
# the Qwen-Image 2.1 files (ROCM_INFERENCE_TEST_QWENIMAGE21=DIR, as t/84); the long job is a 1024 x 1024 image of 40 steps, which is
# cancelled after it starts, so the test takes about a minute (the model's load and a few steps).
my $dirq = $ENV{ROCM_INFERENCE_TEST_QWENIMAGE21};
plan skip_all => 'set ROCM_INFERENCE_TEST_QWENIMAGE21 (the --qwen-image directory) to run' unless $dirq && -d $dirq;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };

my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/qiq.sock";
my $J = JSON::PP->new->utf8->canonical;

sub send_req {  # the connection, the request sent
    my ($method, $target, $data) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = defined $data ? $J->encode($data) : '';
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " . length($body) . "\r\n\r\n$body";
    return $c;
}
sub dechunk {  # the body of a chunked answer (its size lines and CRLFs taken out); the body as it is otherwise
    my ($head, $body) = @_;
    return $body // '' unless ($head // '') =~ /^Transfer-Encoding:\s*chunked/mi;
    my ($out, $rest) = ('', $body // '');
    while ($rest =~ /\A([0-9a-fA-F]+)\r\n/) {
        my ($size, $line) = (hex $1, length $&);
        last if $size == 0;
        $out .= substr($rest, $line, $size);
        $rest = substr($rest, $line + $size + 2);
    }
    return $out;
}
sub read_res {  # (status, body, head): the body de-chunked
    my ($c) = @_;
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = ($head // '') =~ m{^HTTP/1\.1 (\d+)};
    return ($status, dechunk($head, $rest), $head);
}
sub http { read_res(send_req(@_)) }
sub job_state {  # (status, the job's JSON) of the image job ID
    my ($id) = @_;
    my ($st, $body) = http(GET => "/v1/images/jobs/$id");
    return ($st, eval { $J->decode($body) } // {});
}
sub wait_until {  # the job's JSON once $ok says so (or $secs have passed: its last state then)
    my ($id, $ok, $secs) = @_;
    my $until = time + $secs;
    my (undef, $j) = job_state($id);
    while (!$ok->($j) && time < $until) {
        sleep 0.2;
        (undef, $j) = job_state($id);
    }
    return $j;
}

my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--qwen-image', $dirq, '--listen', $sock,
    '--image-queue-wait', 2, '--nolog';
die "cannot start the server: $!" unless $pid;
for (1 .. 600) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server with --image-queue-wait 2 listens') or BAIL_OUT('no server');

# (a) a long job starts (the model loads with it: the wait allows for that)
my ($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-2.1', prompt => 'a red square', size => '1024x1024',
                                                    steps => 40, seed => 1 });
is($st, 202, 'the long job: 202 at once');
my $long = eval { $J->decode($body) } // {};
my $lj = wait_until($long->{id}, sub { $_[0]{status} eq 'in_progress' }, 300);
is($lj->{status}, 'in_progress', '  it runs') or diag $J->encode($lj);

# (b) a job queued behind it: it ends failed after the limit, with the limit's message, and the long job keeps running
($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-2.1', prompt => 'a blue square', size => '256x256',
                                                 steps => 2, seed => 2 });
is($st, 202, 'the queued job: 202 at once');
my $qj = eval { $J->decode($body) } // {};
my (undef, $q0) = job_state($qj->{id});
is($q0->{status}, 'queued', '  it waits behind the long job') or diag $J->encode($q0);
my $failed = wait_until($qj->{id}, sub { $_[0]{status} !~ /\A(?:queued|in_progress)\z/ }, 30);
is($failed->{status}, 'failed', '  after the limit it fails') or diag $J->encode($failed);
like($failed->{error} // '', qr/queued for more than 2 s: it did not start/, '  its error says it did not start');
my (undef, $still) = job_state($long->{id});
is($still->{status}, 'in_progress', '  the running job is not ended by the limit');

# (c) the running job is cancelled by DELETE (the device is free again for the next job)
($st, $body) = http(DELETE => "/v1/images/jobs/$long->{id}");
is($st, 200, 'the long job: DELETE 200');
my $cj = wait_until($long->{id}, sub { $_[0]{status} !~ /\A(?:queued|in_progress)\z/ }, 120);
is($cj->{status}, 'cancelled', '  it ends cancelled') or diag $J->encode($cj);

kill 'TERM', $pid;
close $srv;
done_testing();

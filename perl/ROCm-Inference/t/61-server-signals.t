use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use Time::HiRes qw(sleep);

# The server's threads and its stop signals (PLAN.md item 9's shutdown crash): a SIGTERM taken by one of the ROCm runtime's
# threads ran Perl's handler there, which crashed the process. The server blocks SIGINT / SIGTERM before the engine starts
# any thread, so every thread but its own holds them; Web::Route takes them on the server's thread. Checked with two
# streams running (--parallel 2): each other thread's blocked set (/proc/PID/task/TID/status, SigBlk) has both, and two
# SIGTERMs in a row (as timeout(1) sends them: to the child, then to its group) stop the server with status 0.
my $path = $ENV{ROCM_INFERENCE_TEST_MODEL};
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL to a GGUF model to run' unless $path && -f $path;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
plan skip_all => 'no /proc/self/task' unless -d '/proc/self/task';
require ROCm::Inference;
plan skip_all => "Minijinja $ROCm::Inference::MINIJINJA_VERSION is not installed"
    unless ROCm::Inference::_require_minijinja();

my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/llm.sock";
my $J = JSON::PP->new->utf8->canonical;

sub stream {
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = $J->encode({ messages => [{ role => 'user', content => 'Write a long story about a lighthouse keeper.' }],
                            stream => JSON::PP::true, max_tokens => 4000 });
    print $c "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
             . length($body) . "\r\n\r\n$body";
    return $c;
}

# the blocked signals of each thread of $pid: { tid => mask }
sub blocked {
    my ($pid) = @_;
    my %m;
    opendir my $d, "/proc/$pid/task" or return {};
    for my $tid (grep { /^\d+$/ } readdir $d) {
        open my $fh, '<', "/proc/$pid/task/$tid/status" or next;
        while (<$fh>) { $m{$tid} = hex $1 if /^SigBlk:\s*([0-9a-f]+)/ }
    }
    return \%m;
}
sub has { my ($mask, $sig) = @_; ($mask >> ($sig - 1)) & 1 }

my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--model', $path,
    '--listen', $sock, '--ctx', 4096, '--nolog', '--parallel', 2;
die "cannot start the server: $!" unless $pid;
for (1 .. 600) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server listens') or BAIL_OUT('no server');

my @c = map { stream() } 1 .. 2;
for my $c (@c) {  # (each stream has begun: its first event)
    my $got = '';
    while ($got !~ /data: /) { sysread($c, $got, 4096, length $got) or last }
    like($got, qr/data: /, 'a stream runs');
}
my $m = blocked($pid);
my @other = grep { $_ != $pid } keys %$m;
ok(@other >= 1, scalar(@other) . ' threads besides the server\'s own (the ROCm runtime\'s)');
my @open = grep { !has($m->{$_}, 2) || !has($m->{$_}, 15) } @other;
is(scalar @open, 0, 'each of them holds SIGINT and SIGTERM blocked')
    or diag(join ', ', map { sprintf '%d: %x', $_, $m->{$_} } @open);

kill TERM => $pid;
kill TERM => $pid;
for my $c (@c) { local $/; my $rest = <$c>; close $c }
close $srv;
is($?, 0, 'two SIGTERMs during the streams: the server stops with status 0');
ok(!-e $sock, 'and removes its socket');

done_testing;

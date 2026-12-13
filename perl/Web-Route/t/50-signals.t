use strict;
use warnings;
use Test::More;

use Web::Route qw(run);
use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use POSIX ();
use Time::HiRes qw(time sleep);

# A caller that holds SIGTERM / SIGINT blocked (so that threads its libraries start never take them): run takes them
# while it waits on the sockets and stops, a handler's work is not cut short by one, and run returns with the mask as
# it was. Each case runs a server in a child, which writes what it saw into a file.

route::get '/slow' => sub { sleep 1.0; "slow\n" };

my $dir = tempdir(CLEANUP => 1);
my $TERM = POSIX::SIGTERM();

# a server in a child with SIGTERM and SIGINT blocked: %opt to run; before->() runs in the child before run.
# Returns the child's pid; after run it writes "returned" and whether SIGTERM is still blocked into $dir/$name.out
sub server {
    my ($name, $before, %opt) = @_;
    my $sock = "$dir/$name.sock";
    my $pid = fork // die "fork: $!";
    if (!$pid) {
        POSIX::sigprocmask(POSIX::SIG_BLOCK(), POSIX::SigSet->new(POSIX::SIGINT(), $TERM));
        $before->() if $before;
        run(listen => $sock, timeout => 5, %opt);
        my $mask = POSIX::SigSet->new;
        POSIX::sigprocmask(POSIX::SIG_BLOCK(), POSIX::SigSet->new, $mask);
        open my $fh, '>', "$dir/$name.out" or POSIX::_exit(2);
        print {$fh} 'returned, TERM ', ($mask->ismember($TERM) ? 'blocked' : 'not blocked'), "\n";
        close $fh;
        POSIX::_exit(0);
    }
    for (1 .. 300) { last if -S $sock; sleep 0.01 }
    return ($pid, $sock);
}

# waits at most $secs for the child; its status, or undef when it is still running (then it is killed)
sub reap {
    my ($pid, $secs) = @_;
    my $end = time + $secs;
    while (time < $end) {
        return $? if waitpid($pid, POSIX::WNOHANG()) == $pid;
        sleep 0.02;
    }
    kill 'KILL', $pid;
    waitpid($pid, 0);
    return undef;
}

sub said { open my $fh, '<', "$dir/$_[0].out" or return ''; local $/; <$fh> }

# 1. Idle with no tick (run waits for a connection): a SIGTERM stops it
{
    my ($pid) = server('idle');
    sleep 0.2;
    kill 'TERM', $pid;
    is(reap($pid, 5), 0, 'idle, no tick: SIGTERM stops run');
    is(said('idle'), "returned, TERM blocked\n", 'run returns with SIGTERM blocked, as it was');
}

# 2. A SIGTERM pending before run starts (sent while blocked) is taken at its first wait
{
    my ($pid) = server('pending', sub { kill 'TERM', $$ });
    is(reap($pid, 5), 0, 'a SIGTERM pending before run: run stops at its first wait');
}

# 3. With a tick: the same
{
    my $ticks = 0;
    my ($pid) = server('tick', undef, tick => sub { $ticks++; 0 });
    sleep 0.2;
    kill 'TERM', $pid;
    is(reap($pid, 5), 0, 'with a tick: SIGTERM stops run');
}

# 4. A SIGTERM while a handler works: held until the handler returns; its response is whole, then run stops
{
    my ($pid, $sock) = server('busy');
    my $c = IO::Socket::UNIX->new(Type => SOCK_STREAM, Peer => $sock) or die "connect: $!";
    print {$c} "GET /slow HTTP/1.1\r\nHost: x\r\n\r\n";
    sleep 0.3;
    kill 'TERM', $pid;  # (the handler sleeps 1 s)
    my $res = do { local $/; <$c> } // '';
    like($res, qr/\A HTTP\/1\.1 \s 200 .* \r\n\r\n slow\n \z/xs, 'the handler working at the SIGTERM answers in full');
    is(reap($pid, 5), 0, 'then run stops');
}

# 5. Not blocked by the caller: SIGTERM stops run as before, and the mask is left alone
{
    my $sock = "$dir/plain.sock";
    my $pid = fork // die "fork: $!";
    if (!$pid) {
        POSIX::sigprocmask(POSIX::SIG_UNBLOCK(), POSIX::SigSet->new(POSIX::SIGINT(), $TERM));
        run(listen => $sock, timeout => 5);
        my $mask = POSIX::SigSet->new;
        POSIX::sigprocmask(POSIX::SIG_BLOCK(), POSIX::SigSet->new, $mask);
        POSIX::_exit($mask->ismember($TERM) ? 3 : 0);
    }
    for (1 .. 300) { last if -S $sock; sleep 0.01 }
    sleep 0.1;
    kill 'TERM', $pid;
    is(reap($pid, 5), 0, 'not blocked: SIGTERM stops run, the mask unchanged');
}

done_testing;

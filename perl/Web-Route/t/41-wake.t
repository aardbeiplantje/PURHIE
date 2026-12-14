use strict;
use warnings;
use Test::More;

use Web::Route qw(run defer);
use File::Temp qw(tempdir);
use IO::Select;
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use POSIX ();
use Time::HiRes qw(time sleep);

# wake => sub { handles }: a handle of the program's own (here a child's pipe) that turns readable ends the loop's wait,
# so a request deferred until the child is done is answered as the child ends, not a tick_every (5 s here) later. The
# loop never reads the handle: the tick does.

my $dir = tempdir(CLEANUP => 1);

# a server in a child: /wait is deferred until the tick has seen the end of a child that sleeps 0.3 s
sub server {
    my ($name, %opt) = @_;
    my $sock = "$dir/$name.sock";
    my $pid = fork // die "fork: $!";
    if (!$pid) {
        my ($pipe, $done);
        route::get '/wait' => sub {
            if (!$pipe && !$done) {
                open($pipe, '-|', $^X, '-e', 'select undef, undef, undef, 0.3') or die "child: $!";
            }
            return $done ? "done\n" : defer();
        };
        route::get '/ping' => sub { "pong\n" };
        my $tick = sub {
            return 0 unless $pipe && IO::Select->new($pipe)->can_read(0);
            my $n = sysread($pipe, my $buf, 4096);
            return 0 if $n;  # (output: read, and the end comes later)
            close $pipe;
            ($pipe, $done) = (undef, 1);
            return 0;
        };
        run(listen => $sock, timeout => 5, tick => $tick, tick_every => 5, %opt,
            $opt{wake} ? (wake => sub { $pipe }) : ());
        POSIX::_exit(0);
    }
    for (1 .. 300) { last if -S $sock; sleep 0.01 }
    return ($pid, $sock);
}

sub get {
    my ($sock, $path) = @_;
    my $c = IO::Socket::UNIX->new(Type => SOCK_STREAM, Peer => $sock) or die "connect: $!";
    print {$c} "GET $path HTTP/1.1\r\nHost: x\r\n\r\n";
    return $c;
}

sub body { my ($c) = @_; my $res = do { local $/; <$c> } // ''; $res =~ s/\A.*?\r\n\r\n//s; $res }

sub stop { my ($pid) = @_; kill 'TERM', $pid; waitpid($pid, 0) }

# 1. With wake: the deferred request is answered as the child ends (0.3 s), and the server serves others meanwhile
{
    my ($pid, $sock) = server('wake', wake => 1);
    my $t0 = time;
    my $c = get($sock, '/wait');
    sleep 0.05;
    is(body(get($sock, '/ping')), "pong\n", 'another request is answered while one waits on the child');
    is(body($c), "done\n", 'the deferred request is answered once the child ends');
    my $took = time - $t0;
    cmp_ok($took, '<', 2, sprintf('as the child ends, not a tick_every later (%.2f s)', $took));
    stop($pid);
}

# 2. Without wake: the same request waits for the round's wait (tick_every, 5 s) to run out
{
    my ($pid, $sock) = server('nowake');
    my $t0 = time;
    my $c = get($sock, '/wait');
    is(body($c), "done\n", 'without wake the deferred request is answered too');
    my $took = time - $t0;
    cmp_ok($took, '>', 2, sprintf('but only after the wait runs out (%.2f s)', $took));
    stop($pid);
}

# 3. A wake handle that stays readable and that the tick reads: the loop does not take it for a client
{
    my ($pid, $sock) = server('again', wake => 1);
    is(body(get($sock, '/wait')), "done\n", 'first wait');
    is(body(get($sock, '/wait')), "done\n", 'a second request after the child is gone');
    is(body(get($sock, '/ping')), "pong\n", 'and the others');
    stop($pid);
}

done_testing;

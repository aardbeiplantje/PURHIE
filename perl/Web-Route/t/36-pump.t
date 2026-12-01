use strict;
use warnings;
use Test::More;

use Web::Route qw(run pump);
use File::Temp qw(tempdir);
use IO::Select;
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use POSIX ();
use Time::HiRes qw(time sleep);

# pump: while a handler works (here a loop of 1.5 s calling pump, as a generation's tokens do), a light route is
# answered at once, and any other request waits for the handler to return. Outside run, pump does nothing.
ok(!pump(), 'pump outside run: nothing taken');

route::get '/light' => sub { "light\n" }, light => 1;
route::get '/plain' => sub { "plain\n" };
route::get '/busy' => sub {
    my $end = time + 1.5;
    my $took = 0;
    while (time < $end) {
        $took++ if pump();
        sleep 0.01;
    }
    return "busy $took\n";
};

my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/pump.sock";
my $pid = fork // die "fork: $!";
if (!$pid) {
    run(listen => $sock, timeout => 5);
    POSIX::_exit(0);
}
for (1 .. 300) { last if -S $sock; sleep 0.01 }
ok(-S $sock, 'the server listens') or BAIL_OUT('no server');

sub request {
    my ($path) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    print $c "GET $path HTTP/1.1\r\nHost: x\r\n\r\n";
    return $c;
}

# the whole response (the server closes the connection at its end): (status, body)
sub response {
    my ($c) = @_;
    my $all = '';
    my $ok = eval {
        local $SIG{ALRM} = sub { die "timeout\n" };
        alarm 10;
        local $/;
        $all = <$c>;
        alarm 0;
        1;
    };
    alarm 0;
    return (undef, undef, 'timeout') unless $ok;
    my ($status) = $all =~ m{\AHTTP/1\.1 (\d+)};
    my ($body) = $all =~ /\r\n\r\n(.*)\z/s;
    return ($status, $body);
}

my $busy = request('/busy');
sleep 0.2;  # the handler is running now

my $plain = request('/plain');  # not light: held until the handler returns
my $t0 = time;
my $light = request('/light');
my ($st, $body) = response($light);
my $secs = time - $t0;
is($st, 200, 'a light route answers while the handler works');
is($body, "light\n", 'its body');
ok($secs < 1, sprintf('answered at once (%.2f s, the handler works 1.5 s)', $secs));
ok(!IO::Select->new($busy)->can_read(0), 'the handler has not returned yet');
ok(!IO::Select->new($plain)->can_read(0), 'the plain route waits for the handler (held, not answered)');

($st, $body) = response($busy);
is($st, 200, 'the handler returns its response');
my ($took) = ($body // '') =~ /\Abusy (\d+)\n\z/;
ok(defined $took && $took >= 2, 'pump took the connections of the wait (the light one and the held one, at least)');

($st, $body) = response($plain);
is($st, 200, 'the held request is served after the handler returns');
is($body, "plain\n", 'its body');

kill 'TERM', $pid;
waitpid($pid, 0);
ok(!-e $sock, 'SIGTERM: the server stops and its socket goes');

done_testing;

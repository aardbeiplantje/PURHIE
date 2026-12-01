use strict;
use warnings;
use Test::More;

use Web::Route qw(run pull);
use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use POSIX ();
use JSON::PP;
use Time::HiRes qw(time sleep);

# pull(..., chunked => 1): the body goes with Transfer-Encoding: chunked, each piece a chunk, the zero chunk at the
# end. A body of 3.4 MB in 256 KB slices (over the 1 MB max_pending when sent whole) arrives complete; a handler that
# dies partway leaves no zero chunk, so the client sees the body as incomplete; an empty piece does not end it.

my $size = 3_400_000;
my $big = JSON::PP->new->encode({ created => 1, data => [ { b64_json => join('', map { chr(65 + $_ % 26) } 1 .. $size) } ] });

route::get '/big' => sub {
    my $off = 0;
    return pull(200, ['Content-Type' => 'application/json'], sub {
        my $piece = substr($big, $off, 262144);
        $off += length $piece;
        return $off >= length $big ? \$piece : $piece;
    }, chunked => 1);
};
route::get '/cut' => sub {
    my $n = 0;
    return pull(200, ['Content-Type' => 'text/plain'], sub {
        die "the handler fails\n" if ++$n > 2;
        return "x" x 262144;
    }, chunked => 1);
};
route::get '/empty-first' => sub {
    my $n = 0;
    return pull(200, ['Content-Type' => 'text/plain'], sub {
        $n++;
        return '' if $n == 1;      # nothing yet
        return 'abc' if $n == 2;
        my $last = '';
        return \$last;             # an empty last piece ends the body
    }, chunked => 1);
};
route::get '/plain' => sub {       # not chunked: the body as it is, the end is the close
    my $sent = 0;
    return pull(200, ['Content-Type' => 'text/plain'], sub {
        return undef if $sent;
        $sent = 1;
        return 'plain body';
    });
};

my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/chunked.sock";
my $pid = fork // die "fork: $!";
if (!$pid) {
    open STDERR, '>', "$dir/server.err" or die;
    run(listen => $sock, timeout => 5);
    POSIX::_exit(0);
}
for (1 .. 300) { last if -S $sock; sleep 0.01 }
ok(-S $sock, 'the server listens') or BAIL_OUT('no server');

# the whole response: (headers, raw body), the server closes the connection at its end
sub get {
    my ($path) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    print $c "GET $path HTTP/1.1\r\nHost: x\r\n\r\n";
    my $all = '';
    eval {
        local $SIG{ALRM} = sub { die "timeout\n" };
        alarm 20;
        local $/;
        $all = <$c>;
        alarm 0;
    };
    alarm 0;
    my ($head, $raw) = split /\r\n\r\n/, $all // '', 2;
    return ($head // '', $raw // '');
}

# a chunked body: (data, complete). Complete when the zero-length chunk came.
sub dechunk {
    my ($raw) = @_;
    my $out = '';
    while (1) {
        return ($out, 0) unless $raw =~ s/\A([0-9a-fA-F]+)\r\n//;
        my $n = hex $1;
        return ($out, 1) if $n == 0;
        return ($out, 0) unless length($raw) >= $n + 2;
        $out .= substr($raw, 0, $n, '');
        return ($out, 0) unless $raw =~ s/\A\r\n//;
    }
}

my ($head, $raw) = get('/big');
like($head, qr{^HTTP/1\.1 200}, 'the big answer is a 200');
like($head, qr/^Transfer-Encoding: chunked\r$/mi, 'with Transfer-Encoding: chunked');
unlike($head, qr/^Content-Length:/mi, 'and no Content-Length (the length is not known when the answer starts)');
my ($data, $complete) = dechunk($raw);
ok($complete, 'the zero-length chunk came: the body is complete');
is(length $data, length $big, 'all of its bytes arrive (3.4 MB in 256 KB chunks)');
ok($data eq $big, 'and they are the same bytes');
my $parsed = eval { JSON::PP->new->decode($data) };
ok($parsed && length $parsed->{data}[0]{b64_json} == $size, 'the JSON parses');

($head, $raw) = get('/cut');
like($head, qr/^Transfer-Encoding: chunked/mi, 'the cut answer is chunked too');
($data, $complete) = dechunk($raw);
ok(!$complete, 'a handler that dies: no zero-length chunk, so the body is seen as incomplete');
is(length $data, 2 * 262144, 'the two chunks before the failure arrived');

($head, $raw) = get('/empty-first');
($data, $complete) = dechunk($raw);
ok($complete, 'an empty piece before the data does not end the body; an empty last piece does');
is($data, 'abc', 'its data');

($head, $raw) = get('/plain');
unlike($head, qr/Transfer-Encoding/i, 'a pull without chunked has no transfer encoding');
is($raw, 'plain body', 'and its body as it is');

kill 'TERM', $pid;
waitpid($pid, 0);

done_testing;

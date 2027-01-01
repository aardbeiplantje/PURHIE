#!/usr/bin/env perl
# The reader of JSON request bodies: JSON::XS when it is installed, else JSON::PP, with the same data either way; a
# picture of megabytes in a body does not hold the loop
use strict;
use warnings;
use Test::More;
use IO::Socket::UNIX;
use JSON::PP ();
use Socket qw(SOCK_STREAM);
use Time::HiRes qw(time);

my $HAVE_XS = eval { require JSON::XS; 1 };

# read_with($hide_xs, $raw): the request $raw as Web::Route reads it, in a process of its own:
# { reader, json, bools, plain, status, took }
sub read_with {
    my ($hide, $raw) = @_;
    pipe my $r, my $w or die "pipe: $!";
    my $pid = fork // die "fork: $!";
    if (!$pid) {
        close $r;
        if ($hide) {
            delete $INC{'JSON/XS.pm'};
            unshift @INC, sub { die "JSON::XS is hidden\n" if $_[1] eq 'JSON/XS.pm'; return };
        }
        require Web::Route;
        my ($a, $b) = IO::Socket::UNIX->socketpair(Socket::AF_UNIX(), SOCK_STREAM, 0) or die "socketpair: $!";
        my $kid = fork // die "fork: $!";
        if (!$kid) { close $a; print $b $raw; close $b; require POSIX; POSIX::_exit(0) }
        close $b;
        my $t0 = time;
        my ($req, $status) = Web::Route::_read_request($a, { timeout => 10, max_header => 65536, max_body => 1 << 26 });
        my $took = time - $t0;
        waitpid $kid, 0;
        my $j = $req && $req->{json};
        my %o = (reader => do { no warnings "once"; $Web::Route::JSON_READER }, status => $status, took => $took, json => $j,
                 ref => ref($j) eq 'HASH' ? { map { $_ => ref $j->{$_} } keys %$j } : undef);
        print $w JSON::PP->new->utf8->canonical->encode(\%o);
        close $w;
        require POSIX;
        POSIX::_exit(0);
    }
    close $w;
    my $t = do { local $/; <$r> };
    waitpid $pid, 0;
    return JSON::PP->new->utf8->decode($t);
}
sub post { "POST /x HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: " . length($_[0]) . "\r\n\r\n$_[0]" }

my $url = 'data:image/png;base64,' . ('QUJD' x 500_000);
my $good = qq({"stream":true,"off":false,"none":null,"n":0.7,"text":"\xc3\xa9 \\ud83d\\ude00 \\n","url":"$url"});
for my $hide (0, 1) {
    my $want = !$hide && $HAVE_XS ? 'JSON::XS' : 'JSON::PP';
    my $o = read_with($hide, post($good));
    is($o->{reader}, $want, "the reader is $want");
    is($o->{ref}{$_}, 'JSON::PP::Boolean', "$want: $_ is a JSON::PP::Boolean") for qw(stream off);
    ok($o->{json}{url} eq $url, "$want: the picture is whole");
    is_deeply([@{ $o->{json} }{qw(none n text)}], [ undef, 0.7, "\x{e9} \x{1f600} \n" ], "$want: null, a number, text");
    cmp_ok($o->{took}, '<', 0.5, sprintf '%s: 2 MB read in %.3f s', $want, $o->{took}) if $want eq 'JSON::XS';
    for my $bad ('{"a":1,}', '{"a":1} x', "[\"a\nb\"]", "[\"\xff\"]", '["\ud83d"]') {
        is(read_with($hide, post($bad))->{status}, 400, "$want: invalid JSON is a 400");
    }
}
done_testing;

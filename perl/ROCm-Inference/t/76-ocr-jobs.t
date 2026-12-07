use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use MIME::Base64 qw(encode_base64);
use Time::HiRes qw(sleep);

# The OCR jobs' routes without a model (no --ocr): the queue answers 503 (no OCR model), the list is empty, an unknown job is 404 (its
# content, its cancel too), and GET /v1/version says the OCR jobs are not served. The transcriptions of the model are t/76-ocr.t.
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };

my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/ocr.sock";
my $J = JSON::PP->new->utf8->canonical;

sub http {
    my ($method, $target, $data) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = defined $data ? $J->encode($data) : '';
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " . length($body) . "\r\n\r\n$body";
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = $head =~ m{^HTTP/1\.1 (\d+)};
    return ($status, $rest // '');
}

mkdir "$dir/models" or die "$dir/models: $!";  # (a server needs a model source: an empty directory will do)
my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--models-dir', "$dir/models",
    '--listen', $sock, '--nolog';
die "cannot start the server: $!" unless $pid;
for (1 .. 600) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server listens') or BAIL_OUT('no server');

my ($st, $body) = http(GET => '/v1/version');
my $version = $J->decode($body);
ok(!$version->{features}{ocr_jobs}, 'the version says the OCR jobs are not served without --ocr');

($st, $body) = http(POST => '/v1/ocr/jobs', { model => 'nanonets-ocr2-3b', image => encode_base64('x', '') });
is($st, 503, 'a queue without the model: 503') or diag $body;

($st, $body) = http(GET => '/v1/ocr/jobs');
is($st, 200, 'the list answers 200');
is_deeply($J->decode($body), { object => 'list', data => [] }, 'and it is empty');

($st, $body) = http(GET => '/v1/ocr/jobs/ocr_1_1');
is($st, 404, 'an unknown job: 404') or diag $body;
like($body, qr/no OCR job/, 'and says so');

($st, $body) = http(GET => '/v1/ocr/jobs/ocr_1_1/content');
is($st, 404, 'an unknown job has no content: 404');

($st, $body) = http(DELETE => '/v1/ocr/jobs/ocr_1_1');
is($st, 404, 'an unknown job cannot be cancelled: 404');

kill TERM => $pid;
close $srv;
done_testing;

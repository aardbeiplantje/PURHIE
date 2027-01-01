use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use MIME::Base64 qw(encode_base64);
use Time::HiRes qw(sleep time);

# bin/rocm-inference-server --ocr DIR: nanonets-ocr2-3b on POST /v1/ocr (a picture to its transcription). Checked: the listing (kind ocr,
# unloaded until its first request), the refusals (no picture, not a PNG or JPEG, another model, a chat request for it, max_tokens out of
# range), the transcription of the test picture (t/resources/ocr: a page of 14 lines, 294 tokens) equal to the oracle's answer, and a
# second transcription while one runs (429). Needs the checkpoint directory (ROCM_INFERENCE_TEST_OCR=DIR: the two safetensors files and
# tokenizer.json, as --ocr takes it); about a minute (the model's registration, two transcriptions).
my $dirocr = $ENV{ROCM_INFERENCE_TEST_OCR};
plan skip_all => 'set ROCM_INFERENCE_TEST_OCR (the --ocr directory) to run' unless $dirocr && -d $dirocr;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };

my $res = 't/resources/ocr';
my $picture;
{ open my $fh, '<:raw', "$res/doc_text.png" or die "$res/doc_text.png: $!"; local $/; $picture = <$fh> }
my $want;
{ open my $fh, '<:raw', "$res/answer.txt" or die "$res/answer.txt: $!"; local $/; $want = <$fh> }
$want =~ s/\s+\z//;

my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/ocr.sock";
my $J = JSON::PP->new->utf8->canonical;

sub send_req {  # the connection, the request sent
    my ($method, $target, $data) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = defined $data ? $J->encode($data) : '';
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " . length($body) . "\r\n\r\n$body";
    return $c;
}
sub read_res {  # (status, body, head)
    my ($c) = @_;
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = ($head // '') =~ m{^HTTP/1\.1 (\d+)};
    return ($status, $rest, $head);
}
sub http { read_res(send_req(@_)) }

my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--ocr', $dirocr, '--listen', $sock, '--nolog';
die "cannot start the server: $!" unless $pid;
for (1 .. 600) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server with --ocr listens') or BAIL_OUT('no server');

my ($st, $body) = http(GET => '/v1/models');
my ($m) = grep { $_->{id} eq 'nanonets-ocr2-3b' } eval { @{ $J->decode($body)->{data} } };
ok($m, 'nanonets-ocr2-3b is listed') or diag $body;
is($m && $m->{kind}, 'ocr', 'its kind is ocr');
is_deeply($m && $m->{endpoints}, ['/v1/ocr', '/v1/ocr/jobs'], 'its endpoints');
is($m && $m->{status}{value}, 'unloaded', 'unloaded until its first request');

($st, $body) = http(POST => '/v1/ocr', { model => 'nanonets-ocr2-3b' });
is($st, 400, 'no picture: refused') or diag $body;
($st, $body) = http(POST => '/v1/ocr', { model => 'nanonets-ocr2-3b', image => encode_base64('hello', '') });
is($st, 400, 'a picture that is not a PNG or JPEG: refused') or diag $body;
like($body, qr/not a PNG or JPEG/, 'with the reason');
($st, $body) = http(POST => '/v1/ocr', { model => 'qwen-image-2.1', image => encode_base64($picture, '') });
is($st, 400, 'another model: refused');
($st, $body) = http(POST => '/v1/ocr', { model => 'nanonets-ocr2-3b', image => encode_base64($picture, ''), max_tokens => 0 });
is($st, 400, 'max_tokens 0: refused');
($st, $body) = http(POST => '/v1/chat/completions', { model => 'nanonets-ocr2-3b', messages => [{ role => 'user', content => 'hi' }] });
is($st, 400, 'a chat request for the OCR model: refused') or diag $body;
like($body, qr{/v1/ocr}, 'and it names the endpoint');

# the transcription: the answer waits in a pull response
my ($c1) = send_req(POST => '/v1/ocr', { model => 'nanonets-ocr2-3b', image => encode_base64($picture, '') });
my $t0 = time;
sleep 0.5;
my ($st2, $body2) = http(POST => '/v1/ocr', { model => 'nanonets-ocr2-3b', image => encode_base64($picture, ''), max_tokens => 8 });
is($st2, 429, 'a second transcription while one runs: 429') or diag $body2;
my ($st1, $body1) = read_res($c1);
is($st1, 200, 'the transcription answers 200') or diag $body1;
my $ans = eval { $J->decode($body1) } || {};
is($ans->{object}, 'ocr', 'object: ocr');
is($ans->{model}, 'nanonets-ocr2-3b', 'the model');
is($ans->{finish_reason}, 'stop', 'the text is whole');
is($ans->{text}, $want, 'the text is the oracle\'s answer (294 tokens)') or diag substr($ans->{text} // '', 0, 200);
diag sprintf('the transcription took %.1f s', time - $t0);

# the model is loaded now: its record says so, and a second picture is answered the same
($st, $body) = http(GET => '/v1/models');
($m) = grep { $_->{id} eq 'nanonets-ocr2-3b' } eval { @{ $J->decode($body)->{data} } };
is($m && $m->{status}{value}, 'loaded', 'loaded after its first request');
my ($st3, $body3) = http(POST => '/v1/ocr', { model => 'nanonets-ocr2-3b', image => encode_base64($picture, ''), max_tokens => 16 });
is($st3, 200, 'a short transcription') or diag $body3;
my $ans3 = eval { $J->decode($body3) } || {};
ok(length($ans3->{text} // '') > 0 && length($ans3->{text}) < length($want), 'the answer stops at max_tokens');
is($ans3->{finish_reason}, 'length', 'and says so');

# a long answer (382 tokens) of a taller picture, with max_tokens 2048 (the most: the cache holds it next to the picture): the whole answer, equal to the oracle's
{
    open my $fh, '<:raw', "$res/portrait_page.png" or die "$res/portrait_page.png: $!";
    local $/; my $page = <$fh>; close $fh;
    open my $ah, '<:raw', "$res/portrait_answer.txt" or die "$res/portrait_answer.txt: $!";
    local $/ = undef; my $want_long = <$ah>; close $ah;
    $want_long =~ s/\s+\z//;
    my ($stl, $bodyl) = http(POST => '/v1/ocr', { model => 'nanonets-ocr2-3b', image => encode_base64($page, ''), max_tokens => 2048 });
    is($stl, 200, 'a long answer: 200') or diag substr($bodyl, 0, 200);
    my $ansl = eval { $J->decode($bodyl) } || {};
    is($ansl->{text}, $want_long, 'the long answer (382 tokens) is the oracle\'s') or diag substr($ansl->{text} // '', 0, 200);
}

# the OCR jobs: queued (202), the same text as the synchronous route; a finished job is not cancelled (409); a second job runs while the
# synchronous route is refused (429), and it is cancelled while it runs (it ends at its next token)
my ($jst, $jbody) = http(POST => '/v1/ocr/jobs', { model => 'nanonets-ocr2-3b', image => encode_base64($picture, '') });
is($jst, 202, 'an OCR job is queued: 202') or diag $jbody;
my $job = eval { $J->decode($jbody) } || {};
is($job->{object}, 'ocr.job', 'its object is an OCR job');
my $jid = $job->{id};
my $state = $job->{status} // 'queued';
for (1 .. 600) {
    last if $state =~ /\A(?:completed|failed|cancelled)\z/;
    sleep 0.2;
    $state = $J->decode((http(GET => "/v1/ocr/jobs/$jid"))[1])->{status};
}
is($state, 'completed', 'the job completes') or diag $state;
my ($cst, $cbody) = http(GET => "/v1/ocr/jobs/$jid/content");
is($cst, 200, 'its answer: 200') or diag $cbody;
my $cans = eval { $J->decode($cbody) } || {};
is($cans->{object}, 'ocr', 'the answer is an ocr object');
is($cans->{finish_reason}, 'stop', 'the job\'s text is whole');
is($cans->{text}, $want, 'the job text is the oracle\'s answer (294 tokens)') or diag substr($cans->{text} // '', 0, 200);
($cst, $cbody) = http(DELETE => "/v1/ocr/jobs/$jid");
is($cst, 409, 'a finished job is not cancelled: 409');

($jst, $jbody) = http(POST => '/v1/ocr/jobs', { model => 'nanonets-ocr2-3b', image => encode_base64($picture, '') });
is($jst, 202, 'a second OCR job is queued') or diag $jbody;
my $second = eval { $J->decode($jbody)->{id} } // '';
my $run = 'queued';
for (1 .. 100) {
    $run = $J->decode((http(GET => "/v1/ocr/jobs/$second"))[1])->{status};
    last if $run ne 'queued';
    sleep 0.1;
}
is($run, 'in_progress', 'it runs') or diag $run;
my ($sst, $sbody) = http(POST => '/v1/ocr', { model => 'nanonets-ocr2-3b', image => encode_base64($picture, ''), max_tokens => 8 });
is($sst, 429, 'the synchronous route is refused while a job runs: 429') or diag $sbody;
my ($dst, $dbody) = http(DELETE => "/v1/ocr/jobs/$second");
is($dst, 200, 'a running job is cancelled: 200') or diag $dbody;
my $cend = 'in_progress';
for (1 .. 400) {
    $cend = $J->decode((http(GET => "/v1/ocr/jobs/$second"))[1])->{status};
    last unless $cend eq 'in_progress';
    sleep 0.1;
}
is($cend, 'cancelled', 'it ends cancelled at its next token');

kill 'TERM', $pid;
close $srv;
done_testing;

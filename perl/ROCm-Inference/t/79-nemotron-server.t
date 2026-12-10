use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Select;
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use Time::HiRes qw(sleep);

# The live speech routes of the server (--nemotron): POST /v1/audio/streams, its pieces, GET .../events (server-sent events), GET and
# DELETE. A clip pushed in 80 ms pieces gives the committed text; the events (transcript.delta, then transcript.done) carry the same
# text; the model lists as a stream model; a version request is answered while a two-second piece is still being encoded; and the
# refusals hold (a look-ahead that is not 0, 1, 6 or 13, a piece of odd length, an unknown stream, a stream that has ended). Needs
# ROCM_INFERENCE_TEST_NEMOTRON (the F32 GGUF) and ROCM_INFERENCE_TEST_NEMOTRON_WAV (a 16-bit mono WAV at 16 kHz); a few seconds.
my $gguf = $ENV{ROCM_INFERENCE_TEST_NEMOTRON};
my $wav = $ENV{ROCM_INFERENCE_TEST_NEMOTRON_WAV};
plan skip_all => 'set ROCM_INFERENCE_TEST_NEMOTRON and ROCM_INFERENCE_TEST_NEMOTRON_WAV to run the server test'
    unless $gguf && -f $gguf && $wav && -f $wav;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
require ROCm::Inference;  # (the streams are not chat: no chat template, so no Minijinja is needed)
my $loaded = ROCm::Inference::nemotron_load($gguf);
my $la0 = $loaded->stream_lookahead;
my @langs = $loaded->languages;

my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/llm.sock";
my $J = JSON::PP->new->utf8->canonical;
my $pcm = do {  # the WAV's data chunk: 16-bit mono PCM
    open my $fh, '<:raw', $wav or die "$wav: $!";
    local $/;
    my $bytes = <$fh>;
    my $at = index($bytes, 'data');
    die "$wav: no data chunk\n" if $at < 0;
    substr($bytes, $at + 8);
};

sub http {  # (status, body, head) of one request over the socket; the body is read to the end of the response
    my ($method, $target, $ctype, $body) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nContent-Type: $ctype\r\nContent-Length: " . length($body) . "\r\n\r\n$body";
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = $head =~ m{^HTTP/1\.1 (\d+)};
    return ($status, $rest // '', $head);
}

my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--nemotron', $gguf,
    '--listen', $sock, '--nolog';
die "cannot start the server: $!" unless $pid;
for (1 .. 600) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server with --nemotron listens') or BAIL_OUT('no server');

# the model: a stream model, with the streams endpoint; the version says the feature is there
my ($st, $body) = http(GET => '/v1/models', 'application/json', '');
is($st, 200, 'the models') or diag $body;
my ($model) = grep { ($_->{kind} // '') eq 'stream' } @{ $J->decode($body)->{data} };
ok($model, 'the stream model is listed') or diag $body;
is_deeply($model->{endpoints}, ['/v1/audio/streams'], 'at the streams endpoint');
($st, $body) = http(GET => '/v1/version', 'application/json', '');
ok($J->decode($body)->{features}{audio_streams}, 'the version has the audio_streams feature');

# the refusals that need no model run
($st, $body) = http(POST => '/v1/audio/streams', 'application/json', '{"lookahead":2}');
is($st, 400, 'a look-ahead the model does not take is refused') or diag $body;
like($J->decode($body)->{error}{message}, qr/lookahead: .*\bor 13\b/, 'and the refusal lists the model\'s look-aheads') or diag $body;
($st, $body) = http(POST => '/v1/audio/streams', 'application/json', '{"revise":1}');
is($st, 400, 'a revision of one second is refused') or diag $body;
($st, $body) = http(POST => '/v1/audio/streams/str_nope/audio', 'application/octet-stream', "\0\0");
is($st, 404, 'a push to no stream is refused') or diag $body;
($st, $body) = http(GET => '/v1/audio/streams/str_nope/events', 'text/event-stream', '');
is($st, 404, 'the events of no stream are refused');

# a clip in 80 ms pieces (1280 samples, 2560 bytes), the last one flagged final
($st, $body) = http(POST => '/v1/audio/streams', 'application/json', $J->encode({ lookahead => $la0 }));
is($st, 201, 'a stream opens') or diag $body;
my $id = $J->decode($body)->{id};
like($id, qr/\Astr_[0-9a-f]+\z/, 'and has an id');

# the language: the 40-locale successor takes its locales (auto by default); a model without language prompts (the English one)
# takes none. The test asks the model itself for its list and its default look-ahead.
is($J->decode($body)->{language}, @langs ? 'auto' : undef, 'a stream with no language is in the model\'s default') or diag $body;
if (@langs) {
    ok((grep { $_ eq 'en-US' } @langs), 'the model takes en-US') or diag "@langs";
    ($st, $body) = http(POST => '/v1/audio/streams', 'application/json', '{"language":"en-US"}');
    is($st, 201, 'a stream in en-US opens') or diag $body;
    is($J->decode($body)->{language}, 'en-US', 'and says it is in en-US');
    my $lid = $J->decode($body)->{id};
    ($st, $body) = http(GET => "/v1/audio/streams/$lid", 'application/json', '');
    is($J->decode($body)->{language}, 'en-US', 'the state says so too');
    ($st, $body) = http(DELETE => "/v1/audio/streams/$lid", 'application/json', '');
    is($st, 200, 'the en-US stream is deleted') or diag $body;
    ($st, $body) = http(POST => '/v1/audio/streams', 'application/json', '{"language":"xx-YY"}');
    is($st, 400, 'a locale the model does not take is refused') or diag $body;
    like($J->decode($body)->{error}{message}, qr/not one of the model's languages: .*en-US/, 'and the refusal lists them')
        or diag $body;
    ($st, $body) = http(POST => '/v1/audio/streams', 'application/json', '{"language":["en-US"]}');
    is($st, 400, 'a language that is not a string is refused') or diag $body;
} else {
    ($st, $body) = http(POST => '/v1/audio/streams', 'application/json', '{"language":"en-US"}');
    is($st, 201, 'the English model takes en-US') or diag $body;
    is($J->decode($body)->{language}, undef, 'and its streams have no language') or diag $body;
    my $eid = $J->decode($body)->{id};
    ($st, $body) = http(DELETE => "/v1/audio/streams/$eid", 'application/json', '');
    is($st, 200, 'the en-US stream is deleted') or diag $body;
    ($st, $body) = http(POST => '/v1/audio/streams', 'application/json', '{"language":"auto"}');
    is($st, 201, 'and auto') or diag $body;
    $eid = $J->decode($body)->{id};
    ($st, $body) = http(DELETE => "/v1/audio/streams/$eid", 'application/json', '');
    ($st, $body) = http(POST => '/v1/audio/streams', 'application/json', '{"language":"nl"}');
    is($st, 400, 'another locale is refused by the English model') or diag $body;
    like($J->decode($body)->{error}{message}, qr/English only/, 'and says so') or diag $body;
}

my $piece = 2560;
my $ended;
for (my $pos = 0; $pos < length $pcm; $pos += $piece) {
    my $part = substr($pcm, $pos, $piece);
    my $final = $pos + $piece >= length $pcm ? '?final=1' : '';
    ($st, $body) = http(POST => "/v1/audio/streams/$id/audio$final", 'application/octet-stream', $part);
    is($st, 200, "piece at byte $pos") or do { diag $body; last };
    $ended = $J->decode($body)->{ended};
}
ok($ended, 'the final piece ends the stream');
($st, $body) = http(POST => "/v1/audio/streams/$id/audio", 'application/octet-stream', "\0\0");
is($st, 409, 'a piece after the end is refused');

# the events: the deltas add up to the done event's text, which is the stream's text
($st, $body) = http(GET => "/v1/audio/streams/$id/events", 'text/event-stream', '');
is($st, 200, 'the events') or diag $body;
my @events;
for my $block (split /\n\n/, $body) {
    my ($name) = $block =~ /^event: (\S+)/m;
    my ($data) = $block =~ /^data: (.*)$/m;
    push @events, [ $name, $J->decode($data) ] if $name && defined $data;
}
my @deltas = grep { $_->[0] eq 'transcript.delta' } @events;
my ($done) = grep { $_->[0] eq 'transcript.done' } @events;
ok(@deltas > 0, 'the deltas are sent') or diag $body;
ok($done, 'and the done event') or diag $body;
my $text = join '', map { $_->[1]{text} } @deltas;
is($text, $done->[1]{text}, 'the deltas add up to the done text');
ok(scalar(grep { $_->[0] eq 'transcript.tentative' } @events), 'the tentative text was reported while the stream ran (the revision tier)');
is(scalar(grep { @{ $_->[1]{tokens} } == @{ $_->[1]{frames} } } @deltas), scalar(@deltas), 'each delta has a frame per token');
ok($done->[1]{frames} > 0, 'the done event counts the frames');

($st, $body) = http(GET => "/v1/audio/streams/$id", 'application/json', '');
is($J->decode($body)->{text}, $done->[1]{text}, 'the stream state gives the same text');
is($J->decode($body)->{tentative}, '', 'and no tentative text once it has ended');

# the word events (L5), replayed in order, give the done text; the state gives the same words
my @rw;
my $replay_ok = 1;
for my $ev (grep { $_->[0] =~ /\Atranscript\.word/ } @events) {
    my $e = $ev->[1];
    if ($ev->[0] eq 'transcript.word_removed') { @rw = grep { $_->{word} != $e->{word} } @rw; next }
    my $rec = { map { $_ => $e->{$_} } qw(word text status) };
    my $at = 0;
    if (defined $e->{replaces}) {
        my ($p) = grep { $rw[$_]{word} == $e->{replaces} } 0 .. $#rw;
        $replay_ok = 0 unless defined $p;
        $at = $p // 0;
        splice @rw, $at, 1, $rec if defined $p;
        next;
    }
    if (defined $e->{after}) {
        my ($p) = grep { $rw[$_]{word} == $e->{after} } 0 .. $#rw;
        $replay_ok = 0 unless defined $p;
        $at = ($p // -1) + 1;
    }
    splice @rw, $at, 0, $rec;
}
ok($replay_ok, 'every word event names the word it replaces or follows');
is(join(' ', map { $_->{text} } @rw), $done->[1]{text}, 'the word events, replayed, give the done text');
is(join(' ', map { $_->{text} } @{ $J->decode($body)->{words} }), $done->[1]{text}, 'the state gives the same words');
is(scalar(grep { $_->{status} ne 'final' } @rw), 0, 'every replayed word is final');
is($J->decode($body)->{ended} ? 1 : 0, 1, 'and says it has ended');

# a version request is answered while a two-second piece is being encoded
($st, $body) = http(POST => '/v1/audio/streams', 'application/json', '{}');
is($st, 201, 'a second stream opens') or diag $body;
my $id2 = $J->decode($body)->{id};
is($J->decode($body)->{lookahead}, $la0, 'by default with the model\'s look-ahead');
is($J->decode($body)->{revise}, 32, 'and a revision of 32 s of audio');
my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
my $two = substr($pcm, 0, 64000);
print $c "POST /v1/audio/streams/$id2/audio HTTP/1.1\r\nHost: x\r\nContent-Type: application/octet-stream\r\nContent-Length: "
       . length($two) . "\r\n\r\n$two";
sleep 0.05;  # the piece is dispatched: its encoding runs on the thread
($st, $body) = http(GET => '/v1/version', 'application/json', '');
is($st, 200, 'a version request is answered during a piece');
ok(!IO::Select->new($c)->can_read(0), 'while the piece is still being encoded') or diag 'the piece was already answered';

# another stream opened now, and its piece sent: it waits for the model's thread, and is answered after the two-second piece
($st, $body) = http(POST => '/v1/audio/streams', 'application/json', '{"lookahead":6}');
is($st, 201, 'a third stream opens during a piece') or diag $body;
my $id3 = $J->decode($body)->{id};
my $c3 = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
my $eighty = substr($pcm, 64000, $piece);
print $c3 "POST /v1/audio/streams/$id3/audio HTTP/1.1\r\nHost: x\r\nContent-Type: application/octet-stream\r\nContent-Length: "
        . length($eighty) . "\r\n\r\n$eighty";

my $raw = do { local $/; <$c> };
my ($piece_status) = $raw =~ m{^HTTP/1\.1 (\d+)};
is($piece_status, 200, 'the two-second piece is answered') or diag $raw;
my $raw3 = do { local $/; <$c3> };
my ($piece3_status) = $raw3 =~ m{^HTTP/1\.1 (\d+)};
is($piece3_status, 200, 'the other stream\'s piece is answered once the thread is free') or diag $raw3;
($st, $body) = http(DELETE => "/v1/audio/streams/$id3", 'application/json', '');
is($st, 200, 'the third stream is deleted') or diag $body;

# an odd-length piece is refused; a stream is closed by DELETE, and then it is no more
($st, $body) = http(POST => "/v1/audio/streams/$id2/audio", 'application/octet-stream', "\x01");
is($st, 400, 'an odd-length piece is refused') or diag $body;
($st, $body) = http(DELETE => "/v1/audio/streams/$id2", 'application/json', '');
is($st, 200, 'the stream is deleted') or diag $body;
($st, $body) = http(GET => "/v1/audio/streams/$id2", 'application/json', '');
is($st, 404, 'and it is no more');

kill TERM => $pid;
close $srv;
ok(!-e $sock, 'SIGTERM: the server stops');
done_testing;

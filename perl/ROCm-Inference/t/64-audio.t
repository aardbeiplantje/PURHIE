use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Select;
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use Time::HiRes qw(sleep);
use ROCm::Inference::Multipart;


# the server's transcription, with a speech model (ROCM_INFERENCE_TEST_WHISPER: a Whisper GGUF; ROCM_INFERENCE_TEST_WAV:
# a WAV of the same speech, 16 kHz; its transcription is ROCM_INFERENCE_TEST_TEXT)
my $gguf = $ENV{ROCM_INFERENCE_TEST_WHISPER};
my $wav = $ENV{ROCM_INFERENCE_TEST_WAV};
plan skip_all => 'set ROCM_INFERENCE_TEST_WHISPER and ROCM_INFERENCE_TEST_WAV to run the server test'
    unless $gguf && -f $gguf && $wav && -f $wav;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
require ROCm::Inference;
plan skip_all => 'the Minijinja module is not installed' unless ROCm::Inference::_require_minijinja();

my $want = $ENV{ROCM_INFERENCE_TEST_TEXT} // 'Mr. Quilter is the apostle of the middle classes and we are glad to welcome his gospel.';
my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/llm.sock";
my $J = JSON::PP->new->utf8->canonical;
my $audio = do { open my $fh, '<:raw', $wav or die "$wav: $!"; local $/; <$fh> };

sub http {
    my ($method, $target, $ctype, $body) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nContent-Type: $ctype\r\nContent-Length: " . length($body) . "\r\n\r\n$body";
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = $head =~ m{^HTTP/1\.1 (\d+)};
    return ($status, $rest // '', $head);
}

sub multipart {
    my ($b, @parts) = @_;
    my $body = '';
    for my $p (@parts) {
        my ($name, $data, $filename) = @$p;
        $body .= "--$b\r\nContent-Disposition: form-data; name=\"$name\"" . (defined $filename ? "; filename=\"$filename\"" : '')
               . "\r\n\r\n$data\r\n";
    }
    return $body . "--$b--\r\n";
}

my $b = 'AUDIOBOUNDARY';
my $ct = "multipart/form-data; boundary=$b";
my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--whisper', $gguf,
    '--listen', $sock, '--nolog';
die "cannot start the server: $!" unless $pid;
for (1 .. 600) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server with --whisper listens') or BAIL_OUT('no server');

my ($st, $body) = http(POST => '/v1/audio/transcriptions', $ct, multipart($b, [file => $audio, 'clip.wav'], [model => 'whisper-1'], [language => 'en']));
is($st, 200, 'a transcription') or diag $body;
is($J->decode($body)->{text}, $want, 'the text of the clip');

($st, $body) = http(POST => '/v1/audio/transcriptions', $ct, multipart($b, [file => $audio, 'clip.wav'], [response_format => 'text']));
is($st, 200, 'response_format text');
is($body, $want, 'as plain text');

($st, $body) = http(POST => '/v1/audio/transcriptions', $ct, multipart($b, [model => 'whisper-1']));
is($st, 400, 'no file: refused');
like($J->decode($body)->{error}{message}, qr/file/, 'and the error names the file');

($st, $body) = http(POST => '/v1/audio/transcriptions', $ct, multipart($b, [file => 'not audio at all', 'x.wav']));
is($st, 400, 'not a WAV: refused') or diag $body;

($st, $body) = http(POST => '/v1/audio/transcriptions', $ct, multipart($b, [file => $audio, 'clip.wav'], [language => 'nl-NL']));
is($st, 400, 'a language that is not a code: refused');

($st, $body) = http(POST => '/v1/audio/transcriptions', $ct, multipart($b, [file => $audio, 'clip.wav'], [response_format => 'srt']));
is($st, 400, 'srt is not offered');

# the transcription runs on the model's thread: the loop serves the others meanwhile. A version request sent after a transcription answers
# first, and a second transcription waits its turn and answers the same text
sub send_only {
    my ($method, $target, $ctype, $data) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nContent-Type: $ctype\r\nContent-Length: " . length($data) . "\r\n\r\n$data";
    return $c;
}
sub read_res {  # (status, body) of a connection, read to its end
    my ($c) = @_;
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = ($head // '') =~ m{^HTTP/1\.1 (\d+)};
    return ($status, $rest // '');
}
{
    my $clip = multipart($b, [file => $audio, 'clip.wav'], [language => 'en']);
    my $ta = send_only(POST => '/v1/audio/transcriptions', $ct, $clip);
    my $tb = send_only(POST => '/v1/audio/transcriptions', $ct, $clip);
    my $tv = send_only(GET => '/v1/version', 'application/json', '');
    my ($first) = IO::Select->new($ta, $tv)->can_read(30);
    is($first, $tv, 'the version answers before the transcription sent before it') or diag 'the transcription answered first';
    my ($sv) = read_res($tv);
    is($sv, 200, 'the version: 200');
    my ($sa, $ba) = read_res($ta);
    is($sa, 200, 'the first transcription: 200');
    is($J->decode($ba)->{text}, $want, 'and its text');
    my ($sb, $bb) = read_res($tb);
    is($sb, 200, 'the second transcription waited its turn: 200');
    is($J->decode($bb)->{text}, $want, 'and its text is the same');
}

# a client that leaves takes its transcription with it: a long clip that runs (the clip 50 times, 293 s: about 31 s to transcribe) is
# cancelled at its next token or window, and one that waits behind it leaves the queue. The next transcription answers in a few
# seconds, not after both (about 62 s).
{
    my $long = multipart($b, [file => long_wav($audio, 50), 'long.wav'], [language => 'en']);
    my $la = send_only(POST => '/v1/audio/transcriptions', $ct, $long);
    my $lb = send_only(POST => '/v1/audio/transcriptions', $ct, $long);
    sleep 1.5;
    close $la;
    close $lb;
    my $t0 = Time::HiRes::time();
    my ($s, $body) = http(POST => '/v1/audio/transcriptions', $ct, multipart($b, [file => $audio, 'clip.wav'], [language => 'en']));
    my $took = Time::HiRes::time() - $t0;
    is($s, 200, 'a transcription after two clients left theirs') or diag $body;
    is(eval { $J->decode($body)->{text} }, $want, 'and its text');
    cmp_ok($took, '<', 10, 'it did not wait for theirs') or diag sprintf '%.1f s', $took;
}

kill TERM => $pid;
close $srv;
ok(!-e $sock, 'SIGTERM: the server stops');
done_testing;

sub long_wav {  # the WAV's samples repeated $n times (its fmt chunk kept, the RIFF and data sizes rewritten)
    my ($wav, $n) = @_;
    my ($fmt, $data);
    my $off = 12;
    while ($off + 8 <= length $wav) {
        my ($id, $size) = unpack 'a4 V', substr($wav, $off, 8);
        my $body = substr($wav, $off + 8, $size);
        $fmt = $body if $id eq 'fmt ';
        $data = $body if $id eq 'data';
        $off += 8 + $size + ($size & 1);
    }
    die "not a PCM WAV\n" unless defined $fmt && defined $data;
    my $pcm = $data x $n;
    return 'RIFF' . pack('V', 4 + 8 + length($fmt) + 8 + length $pcm) . 'WAVE' . 'fmt ' . pack('V', length $fmt) . $fmt
         . 'data' . pack('V', length $pcm) . $pcm;
}

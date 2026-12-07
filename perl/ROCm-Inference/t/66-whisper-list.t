use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use Time::HiRes qw(sleep);
use ROCm::Inference::GGUF qw(gguf_write_header);

# GET /v1/models lists a Whisper model with its capabilities: transcription, translation (only when its vocabulary has the
# <|translate|> marker: an English-only model has none) and long_form. The listing reads the GGUF header alone, so two
# fake headers (no tensors, the vocabularies of a multilingual and of an English-only model) need no model. With
# ROCM_INFERENCE_TEST_WHISPER (a Whisper GGUF) the real file is listed with --whisper.
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
require ROCm::Inference;
plan skip_all => 'the Minijinja module is not installed' unless ROCm::Inference::_require_minijinja();

my $T_STRING = ROCm::Inference::GGUF::T_STRING();
my $T_ARRAY  = ROCm::Inference::GGUF::T_ARRAY();
my $J = JSON::PP->new->utf8->canonical;
my $dir = tempdir(CLEANUP => 1);

sub fake_whisper {  # a GGUF header of architecture whisper with this vocabulary
    my ($path, @tokens) = @_;
    my $kv = [ ['general.architecture', $T_STRING, 'whisper'],
               ['tokenizer.ggml.tokens', $T_ARRAY, [$T_STRING, [@tokens]]] ];
    my ($h) = gguf_write_header($kv, []);
    open my $fh, '>:raw', $path or die "$path: $!";
    print {$fh} $h;
    close $fh or die "$path: $!";
}

sub start_server {  # bin/rocm-inference-server with these arguments: the pid, the pipe, the socket
    my ($tag, @args) = @_;
    my $sock = "$dir/$tag.sock";
    my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', @args, '--listen', $sock, '--nolog';
    die "cannot start the server: $!" unless $pid;
    for (1 .. 600) { last if -S $sock; sleep 0.1 }
    return ($pid, $srv, $sock);
}

sub http {
    my ($sock, $method, $target, $ctype, $body) = @_;
    $ctype //= 'application/json';
    $body //= '';
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nContent-Type: $ctype\r\nContent-Length: " . length($body) . "\r\n\r\n$body";
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = $head =~ m{^HTTP/1\.1 (\d+)};
    return ($status, $rest // '');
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

sub listed {  # the entry of model $id in GET /v1/models
    my ($sock, $id) = @_;
    my ($st, $body) = http($sock, GET => '/v1/models');
    is($st, 200, 'GET /v1/models: 200');
    my ($e) = grep { $_->{id} eq $id } @{ $J->decode($body)->{data} };
    ok($e, "$id is listed") or diag $body;
    return $e // {};
}

my $b = 'WHISPERLISTBOUNDARY';
my $ct = "multipart/form-data; boundary=$b";
my $wav = 'RIFF not really a WAV, rejected after the task check';

# an English-only model: no translation
my $en_dir = "$dir/english";
mkdir $en_dir or die "$en_dir: $!";
fake_whisper("$en_dir/whisper-en.gguf", '<|endoftext|>', '<|en|>', '<|transcribe|>', '<|notimestamps|>');
{
    my ($pid, $srv, $sock) = start_server('english', '--models-dir', $en_dir);
    ok(-S $sock, 'the server with an English-only model listens') or BAIL_OUT('no server');

    my $e = listed($sock, 'whisper-en');
    is($e->{kind}, 'transcription', 'English-only: kind transcription');
    is_deeply($e->{endpoints}, ['/v1/audio/transcriptions'], 'English-only: its endpoint');
    is_deeply($e->{capabilities}, ['transcription', 'long_form'], 'English-only: capabilities without translation');
    is($e->{status}{value}, 'unloaded', 'English-only: listed unloaded (not loaded for the listing)');

    my ($st, $body) = http($sock, GET => '/v1/models?kind=transcription');
    is_deeply([ map { $_->{id} } @{ $J->decode($body)->{data} } ], ['whisper-en'], '?kind=transcription lists it');

    ($st, $body) = http($sock, POST => '/v1/audio/transcriptions', $ct,
                        multipart($b, [file => $wav, 'clip.wav'], [task => 'translate']));
    is($st, 400, 'task translate on an English-only model: 400') or diag $body;
    like($body, qr/does not translate/, 'and it says so');

    kill TERM => $pid;
    close $srv;
    ok(!-e $sock, 'SIGTERM: the server stops');
}

# a multilingual model: translation is listed, and the task is not refused
my $multi_dir = "$dir/multilingual";
mkdir $multi_dir or die "$multi_dir: $!";
fake_whisper("$multi_dir/whisper-multi.gguf", '<|endoftext|>', '<|en|>', '<|fr|>', '<|transcribe|>', '<|translate|>',
             '<|notimestamps|>');
{
    my ($pid, $srv, $sock) = start_server('multi', '--models-dir', $multi_dir);
    ok(-S $sock, 'the server with a multilingual model listens') or BAIL_OUT('no server');

    my $e = listed($sock, 'whisper-multi');
    is_deeply($e->{capabilities}, ['transcription', 'translation', 'long_form'], 'multilingual: capabilities with translation');

    my ($st, $body) = http($sock, POST => '/v1/audio/transcriptions', $ct,
                           multipart($b, [file => $wav, 'clip.wav'], [task => 'translate']));
    isnt($st, 400, 'task translate on a multilingual model is not refused by the task check');

    kill TERM => $pid;
    close $srv;
    ok(!-e $sock, 'SIGTERM: the server stops');
}

# the real model (ROCM_INFERENCE_TEST_WHISPER): its vocabulary has the translation marker
my $real = $ENV{ROCM_INFERENCE_TEST_WHISPER};
SKIP: {
    skip 'set ROCM_INFERENCE_TEST_WHISPER to a Whisper GGUF to list the real model', 1 unless $real && -f $real;
    my ($pid, $srv, $sock) = start_server('real', '--whisper', $real);
    ok(-S $sock, 'the server with the real model listens') or BAIL_OUT('no server');
    my $e = listed($sock, do { (my $n = $real) =~ s{.*/}{}; $n =~ s/\.gguf\z//; $n });
    is_deeply($e->{capabilities}, ['transcription', 'translation', 'long_form'], 'the real model: capabilities with translation');
    kill TERM => $pid;
    close $srv;
}

done_testing;

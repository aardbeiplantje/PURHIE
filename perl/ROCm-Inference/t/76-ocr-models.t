use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use MIME::Base64 qw(encode_base64);
use Time::HiRes qw(sleep);
use ROCm::Inference::GGUF qw(gguf_write_header);
use ROCm::Inference ();

# The OCR models of the server, with stand-ins (no GPU, no weights): a GGUF header of architecture qwen35 with the character vocabulary
# is Surya (an OCR model) when NAME.mmproj.gguf is beside it, and is never a chat model; a qwen35 header with the BPE vocabulary is a
# chat model; a character header without its tower is neither. The server starts with --models-dir alone (no --ocr) and then with
# --ocr DIR beside it: Nanonets is the default, and max_tokens is checked against each model's own limit (Nanonets 2048, Surya 8192). Nothing here loads a model (no transcription is asked for): the stand-ins are never run.
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };

my $T_STRING = ROCm::Inference::GGUF::T_STRING();
my $J = JSON::PP->new->utf8->canonical;
my $dir = tempdir(CLEANUP => 1);
my $PNG = "\x89PNG\r\n\x1a\n" . ("\0" x 16);

sub fake_gguf {  # a GGUF header (no tensors): the architecture and the tokenizer kind
    my ($path, $arch, $tok) = @_;
    my ($h) = gguf_write_header([['general.architecture', $T_STRING, $arch], ['tokenizer.ggml.model', $T_STRING, $tok]], []);
    open my $fh, '>:raw', $path or die "$path: $!";
    print {$fh} $h;
    close $fh or die "$path: $!";
}
sub fake_file {
    my ($path, $bytes) = @_;
    open my $fh, '>:raw', $path or die "$path: $!";
    print {$fh} $bytes;
    close $fh or die "$path: $!";
}

my $models = "$dir/models";
mkdir $models or die "$models: $!";
fake_gguf("$models/surya-ocr-2.5.gguf", 'qwen35', 'char');
fake_file("$models/surya-ocr-2.5.mmproj.gguf", 'x' x 64);
fake_gguf("$models/plain-chat.gguf", 'qwen35', 'gpt2');
fake_gguf("$models/no-tower.gguf", 'qwen35', 'char');  # a character vocabulary without its tower: not an OCR model

my $nano = "$dir/nano";  # Nanonets's directory: its files are only looked for (the stand-in is never loaded)
mkdir $nano or die "$nano: $!";
fake_file("$nano/$_", 'x' x 8) for qw(model-00001-of-00002.safetensors model-00002-of-00002.safetensors tokenizer.json);

sub start_server {  # bin/rocm-inference-server with these arguments: the pid, the pipe, the socket
    my ($tag, @args) = @_;
    my $sock = "$dir/$tag.sock";
    my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', @args, '--listen', $sock, '--nolog';
    die "cannot start the server: $!" unless $pid;
    for (1 .. 600) { last if -S $sock; sleep 0.1 }
    return ($pid, $srv, $sock);
}

sub http {  # (status, body) of one request; $data is encoded as JSON when given
    my ($sock, $method, $target, $data) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = defined $data ? $J->encode($data) : '';
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " . length($body) . "\r\n\r\n$body";
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = ($head // '') =~ m{^HTTP/1\.1 (\d+)};
    return ($status, $rest // '');
}

sub listed {  # the entry of a model in GET /v1/models (?kind=...), or undef
    my ($sock, $id, $kind) = @_;
    my ($st, $body) = http($sock, GET => '/v1/models' . (defined $kind ? "?kind=$kind" : ''));
    my ($m) = grep { $_->{id} eq $id } eval { @{ $J->decode($body)->{data} } };
    return $m;
}

my ($pid, $srv, $sock) = start_server('surya', '--models-dir', $models);
ok(-S $sock, 'the server with --models-dir alone listens') or BAIL_OUT('no server');

# Surya is listed as an OCR model, with its endpoints and its limit; it is not a chat model
my $s = listed($sock, 'surya-ocr-2.5');
ok($s, 'surya-ocr-2.5 is listed') or diag explain $s;
is($s && $s->{kind}, 'ocr', 'its kind is ocr');
is_deeply($s && $s->{capabilities}, ['ocr'], 'its capability is ocr');
is_deeply($s && $s->{endpoints}, ['/v1/ocr', '/v1/ocr/jobs'], 'its endpoints');
is_deeply($s && $s->{limits}, { max_tokens_max => 8192, max_tokens_default => 8192 }, 'its max_tokens: 8192');
is($s && $s->{status}{value}, 'unloaded', 'unloaded until its first request');
ok(!listed($sock, 'surya-ocr-2.5', 'chat'), 'Surya is not a chat model');
ok(listed($sock, 'plain-chat', 'chat'), 'a qwen35 model with the BPE vocabulary is a chat model');
ok(!listed($sock, 'no-tower'), 'a character vocabulary without its tower is not listed');

my ($st, $body) = http($sock, GET => '/v1/version');
ok($J->decode($body)->{features}{ocr_jobs}, 'the version says the OCR jobs are served');

# the refusals: a chat request for it, an unknown model (the choices are named), max_tokens out of its range
($st, $body) = http($sock, POST => '/v1/chat/completions', { model => 'surya-ocr-2.5', messages => [{ role => 'user', content => 'hi' }] });
is($st, 400, 'a chat request for Surya: 400') or diag $body;
like($body, qr{/v1/ocr}, 'and it names the endpoint');

($st, $body) = http($sock, POST => '/v1/ocr', { model => 'nope', image => encode_base64($PNG, '') });
is($st, 400, 'an unknown OCR model: 400') or diag $body;
like($body, qr/surya-ocr-2\.5/, 'and names the OCR models');

($st, $body) = http($sock, POST => '/v1/ocr/jobs', { model => 'nope', image => encode_base64($PNG, '') });
is($st, 400, 'an unknown OCR model for a job: 400') or diag $body;
like($body, qr/surya-ocr-2\.5/, 'and names the choices there too');

($st, $body) = http($sock, POST => '/v1/ocr', { model => 'surya-ocr-2.5', image => encode_base64($PNG, ''), max_tokens => 8193 });
is($st, 400, 'max_tokens above 8192 for Surya: 400') or diag $body;
like($body, qr/1 to 8192/, 'and it names the limit');

($st, $body) = http($sock, POST => '/v1/ocr', { model => 'surya-ocr-2.5', image => encode_base64($PNG, ''), max_tokens => 0 });
is($st, 400, 'max_tokens 0: 400');

kill TERM => $pid;
close $srv;

# --ocr DIR beside the models: Nanonets is the default (no model named) and its limit is 2048
($pid, $srv, $sock) = start_server('both', '--models-dir', $models, '--ocr', $nano);
ok(-S $sock, 'the server with --ocr and --models-dir listens') or BAIL_OUT('no server');

my $n = listed($sock, 'nanonets-ocr2-3b');
ok($n, 'nanonets-ocr2-3b is listed') or diag explain $n;
is($n && $n->{kind}, 'ocr', 'its kind is ocr');
is_deeply($n && $n->{limits}, { max_tokens_max => 2048, max_tokens_default => 2048 }, 'its max_tokens: 2048');
ok(listed($sock, 'surya-ocr-2.5'), 'Surya is still listed beside it');

($st, $body) = http($sock, POST => '/v1/ocr', { image => encode_base64($PNG, ''), max_tokens => 2049 });
is($st, 400, 'with no model, the default (Nanonets) limits max_tokens to 2048: 400') or diag $body;
like($body, qr/1 to 2048/, 'and it names the Nanonets limit');

kill TERM => $pid;
close $srv;
done_testing;

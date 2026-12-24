use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use MIME::Base64 qw(decode_base64 encode_base64);
use Time::HiRes qw(sleep time);

# FLUX.2 dev's edit through the server: the synchronous /v1/images/edits and the edit job, the same bytes for the same request; the
# guidance is used; a LoRA is refused. Set ROCM_INFERENCE_TEST_FLUX2_DEV (flux2_dev_fp8mixed.safetensors),
# ROCM_INFERENCE_TEST_FLUX2_DEV_TEXT (mistral_3_small_flux2_bf16.safetensors), ROCM_INFERENCE_TEST_FLUX2_DEV_TOKENIZER (Mistral-Small-3.1's
# tokenizer.json), ROCM_INFERENCE_TEST_FLUX2_VAE and ROCM_INFERENCE_TEST_FLUX2_EDIT (a PNG picture, /data/flux2-edit-ref/a/ref.png); about
# two minutes, and 74 GB of memory. The accuracy is tests/flux2_edit_verify's
my %f = map { $_ => $ENV{"ROCM_INFERENCE_TEST_FLUX2_$_"} } qw(DEV DEV_TEXT DEV_TOKENIZER VAE EDIT);
plan skip_all => 'set ROCM_INFERENCE_TEST_FLUX2_DEV, _DEV_TEXT, _DEV_TOKENIZER, _VAE and _EDIT (files) to run'
    if grep { !defined $_ || !-f $_ } values %f;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
my $edit_file = $f{EDIT};
my $sock = "/tmp/rocm-inference-devedit-$$.sock";
my $J = JSON::PP->new->utf8->canonical;

sub send_req {  # the connection, the request sent
    my ($method, $target, $data) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = defined $data ? $J->encode($data) : '';
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " . length($body) . "\r\n\r\n$body";
    return $c;
}
sub dechunk {  # the body of a chunked answer (its size lines and CRLFs taken out); the body as it is otherwise
    my ($head, $body) = @_;
    return $body // '' unless ($head // '') =~ /^Transfer-Encoding:\s*chunked/mi;
    my ($out, $rest) = ('', $body // '');
    while ($rest =~ /\A([0-9a-fA-F]+)\r\n/) {
        my ($size, $line) = (hex $1, length $&);
        last if $size == 0;
        $out .= substr($rest, $line, $size);
        $rest = substr($rest, $line + $size + 2);
    }
    return $out;
}
sub read_res {  # (status, body, head): the body de-chunked
    my ($c) = @_;
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = ($head // '') =~ m{^HTTP/1\.1 (\d+)};
    return ($status, dechunk($head, $rest), $head);
}
sub http { read_res(send_req(@_)) }
sub png_info {  # (width, height) of a PNG's IHDR, or ()
    my ($png) = @_;
    return () unless defined $png && length $png > 33 && substr($png, 0, 8) eq "\x89PNG\r\n\x1a\n" && substr($png, 12, 4) eq 'IHDR';
    return (unpack('N', substr($png, 16, 4)), unpack('N', substr($png, 20, 4)));
}
sub image_job {  # POST /v1/images/jobs with the body, polled until it ends: (the answer's status, the job's entry, its PNG when completed)
    my ($data) = @_;
    $data = { %$data, response_format => "png" };  # (the job's content is the PNG itself, not its base64 JSON)
    my ($st, $body) = http(POST => '/v1/images/jobs', $data);
    return ($st, undef, undef) unless $st == 202;
    my $id = eval { $J->decode($body)->{id} } or return ($st, undef, undef);
    my $entry;
    for (1 .. 1200) {
        (undef, $body) = http(GET => "/v1/images/jobs/$id");
        $entry = eval { $J->decode($body) } or last;
        last if $entry->{status} =~ /\A(?:completed|failed|cancelled)\z/;
        sleep 0.25;
    }
    return ($st, $entry, undef) unless $entry && $entry->{status} eq 'completed';
    (undef, my $png) = http(GET => "/v1/images/jobs/$id/content");
    return ($st, $entry, $png);
}

my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--flux2-dev', $f{DEV}, '--flux2-dev-text', $f{DEV_TEXT},
    '--flux2-dev-tokenizer', $f{DEV_TOKENIZER}, '--flux2-vae', $f{VAE}, '--flux2-dev-lora', "any=$f{VAE},recipe=plain", '--listen', $sock, '--nolog';
die "cannot start the server: $!" unless $pid;
for (1 .. 600) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server with --flux2-dev listens') or BAIL_OUT('no server');

open my $pf, '<:raw', $edit_file or die "$edit_file: $!";
my $picture = do { local $/; <$pf> };
close $pf;
my %req = (model => 'flux2-dev', prompt => 'make the red disc blue', image => encode_base64($picture, ''), steps => 2, seed => 0);

my ($st, $body) = http(GET => '/v1/models?kind=image');
my ($m) = grep { $_->{id} eq 'flux2-dev' } eval { @{ $J->decode($body)->{data} } };
like(($m && $m->{description}) // '', qr/edits a picture/, 'flux2-dev is listed, its description names the edit') or diag $body;
for my $r (['/v1/images/edits', 'the edit'], ['/v1/images/jobs', 'the edit job']) {
    ($st, $body) = http(POST => $r->[0], { %req, lora => 'any' });
    is($st, 400, "$r->[1] with a LoRA: refused") or diag $body;
    like($body // '', qr/an edit takes none/, 'with the reason');
}

($st, $body) = http(POST => '/v1/images/edits', { %req, guidance => 4 });
is($st, 200, 'the edit') or diag substr($body // '', 0, 300);
my $b = eval { $J->decode($body)->{data}[0]{b64_json} };
my $sync = defined $b ? decode_base64($b) : undef;
is_deeply([ png_info($sync) ], [288, 192], 'its size: the picture\'s edit size (288 x 192)');

# (the default guidance is 4: the same bytes without it)
my ($jst, $entry, $jpng) = image_job({ %req });
is($jst, 202, 'an edit job: accepted');
is($entry && $entry->{status}, 'completed', 'the edit job completes') or diag $J->encode($entry // {});
ok($entry && $entry->{options}{edit}, 'the job is an edit (its options say so)');
ok($jpng && $sync && $jpng eq $sync, 'the job gives the synchronous edit\'s bytes');

($st, $body) = http(POST => '/v1/images/edits', { %req, guidance => 1, response_format => 'png' });
is($st, 200, 'the edit with another guidance');
is_deeply([ png_info($body) ], [288, 192], 'a PNG of the same size');
ok($sync && $body ne $sync, 'the synchronous edit uses the request\'s guidance');

my (undef, $sized, $spng) = image_job({ %req, size => '256x256' });
is($sized && $sized->{status}, 'completed', 'the edit job with a size completes') or diag $J->encode($sized // {});
is_deeply([ png_info($spng) ], [304, 208], 'a size is the pixel budget: the picture\'s shape at 256 x 256 pixels (304 x 208)');

kill TERM => $pid;
close $srv;
done_testing;

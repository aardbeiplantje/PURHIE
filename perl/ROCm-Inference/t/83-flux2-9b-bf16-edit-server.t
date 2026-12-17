# FLUX.2 klein 9B BF16's edit on the server (bin/rocm-inference-server --flux2-9b FILE --flux2-9b-text DIR --flux2-vae FILE): POST
# /v1/images/edits (its answer waits in a pull response) and POST /v1/images/jobs with an image (its answer is the job's content). The BF16
# transformer is windowed (registered block by block), so this is the windowed sampler's edit. Checked: the listing's description names the
# edit; the refusals (no picture, the NVFP4 9B, which this server does not serve, a size that is not a multiple of 16, bytes that are not a
# picture); the synchronous edit is the picture's edit size (288 x 192 for the 300 x 200 reference); the job's bytes equal the synchronous
# edit's (the same seed and steps); a size is the pixel budget of the output (256 x 256 gives 304 x 208). Needs
# ROCM_INFERENCE_TEST_FLUX2_9B_BF16 (the BF16 checkpoint, flux-2-klein-9b.safetensors), ROCM_INFERENCE_TEST_FLUX2_9B_TEXT (the Qwen3-8B
# directory: its model.safetensors.index.json and tokenizer.json), ROCM_INFERENCE_TEST_FLUX2_VAE (flux2-vae.safetensors) and
# ROCM_INFERENCE_TEST_FLUX2_EDIT (a PNG picture, e.g. /data/flux2-edit-ref/a/ref.png); about three minutes (the model's load, three edits of
# four steps). ROCM_INFERENCE_TEST_OUT_DIR, if set, keeps the synchronous edit's PNG in that directory, to look at.
use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use MIME::Base64 qw(decode_base64 encode_base64);
use Time::HiRes qw(sleep time);

my $f9 = $ENV{ROCM_INFERENCE_TEST_FLUX2_9B_BF16};
my $text9 = $ENV{ROCM_INFERENCE_TEST_FLUX2_9B_TEXT};
my $vae = $ENV{ROCM_INFERENCE_TEST_FLUX2_VAE};
my $edit_file = $ENV{ROCM_INFERENCE_TEST_FLUX2_EDIT};
my $out_dir = $ENV{ROCM_INFERENCE_TEST_OUT_DIR};
plan skip_all => 'set ROCM_INFERENCE_TEST_FLUX2_9B_BF16 (the BF16 checkpoint), ROCM_INFERENCE_TEST_FLUX2_9B_TEXT (Qwen3-8B), ROCM_INFERENCE_TEST_FLUX2_VAE and ROCM_INFERENCE_TEST_FLUX2_EDIT (a PNG picture) to run'
    unless $f9 && -f $f9 && $text9 && -d $text9 && $vae && -f $vae && $edit_file && -f $edit_file;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };

my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/flux2-9b-bf16.sock";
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

my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--flux2-9b', $f9, '--flux2-9b-text', $text9,
    '--flux2-vae', $vae, '--listen', $sock, '--nolog';
die "cannot start the server: $!" unless $pid;
for (1 .. 3000) { last if -S $sock; sleep 0.1 }  # (the flag's model loads before the socket opens)
ok(-S $sock, 'the server with --flux2-9b listens') or BAIL_OUT('no server');

open my $pf, '<:raw', $edit_file or die "$edit_file: $!";
my $picture = do { local $/; <$pf> };
close $pf;
my $b64 = encode_base64($picture, '');
my $prompt = 'a red lego minifigure holding a sign that says HELLO';

my ($st, $body) = http(GET => '/v1/models?kind=image');
my ($m) = grep { $_->{id} eq 'flux2-klein-9b' } eval { @{ $J->decode($body)->{data} } };
ok($m, 'flux2-klein-9b is listed') or diag $body;
like(($m && $m->{description}) // '', qr/edits a picture/, 'its description names the edit');

($st, $body) = http(POST => '/v1/images/edits', { model => 'flux2-klein-9b', prompt => $prompt });
is($st, 400, 'an edit without a picture: refused') or diag $body;
like($body // '', qr/'image' is required/, 'with the reason');
($st, $body) = http(POST => '/v1/images/edits', { model => 'flux2-klein-9b-nvfp4', prompt => $prompt, image => $b64 });
is($st, 503, 'the NVFP4 9B edit: that model is not served by this server') or diag $body;
like($body // '', qr/is not served/, 'with the reason');
($st, $body) = http(POST => '/v1/images/edits', { model => 'flux2-klein-9b', prompt => $prompt, image => $b64, size => '100x100' });
is($st, 400, 'an edit with a size that is not a multiple of 16: refused') or diag $body;
like($body // '', qr/multiples of 16/, 'with the reason');
($st, $body) = http(POST => '/v1/images/jobs', { model => 'flux2-klein-9b', prompt => $prompt, image => 'not a picture at all!' });
is($st, 400, 'a job with bytes that are not a picture: refused') or diag $body;

# the synchronous edit: the picture's own edit size (288 x 192), the PNG base64 in data[0].b64_json
($st, $body) = http(POST => '/v1/images/edits', { model => 'flux2-klein-9b', prompt => $prompt, image => $b64, steps => 4, seed => 0 });
is($st, 200, 'the edit') or diag substr($body // '', 0, 300);
my $b = eval { $J->decode($body)->{data}[0]{b64_json} };
my $sync = defined $b ? decode_base64($b) : undef;
is_deeply([ png_info($sync) ], [288, 192], 'the edit: the picture\'s edit size (288 x 192)');
if (defined $out_dir && defined $sync) {
    open my $po, '>:raw', "$out_dir/flux2-klein-9b-bf16-edit.png" or die "$out_dir: $!";
    print $po $sync;
    close $po;
}

# the job, with the same seed and steps (no size): the same bytes as the synchronous edit
my ($jst, $entry, $jpng) = image_job({ model => 'flux2-klein-9b', prompt => $prompt, image => $b64, steps => 4, seed => 0 });
is($jst, 202, 'an edit job: accepted');
is($entry && $entry->{status}, 'completed', 'the edit job completes') or diag $J->encode($entry // {});
ok($entry && $entry->{options}{edit}, 'the job is an edit (its options say so)');
is($jpng, $sync, 'the job gives the synchronous edit\'s bytes (the same seed, steps and size)');

# a size is the output's pixel budget: the picture's shape (3 : 2) at 256 x 256 pixels, 304 x 208
my (undef, $sized, $spng) = image_job({ model => 'flux2-klein-9b', prompt => $prompt, image => $b64, size => '256x256', steps => 4, seed => 0 });
is($sized && $sized->{status}, 'completed', 'the edit job with a size completes') or diag $J->encode($sized // {});
is_deeply([ png_info($spng) ], [304, 208], 'a size is the pixel budget: the picture\'s shape at 256 x 256 pixels (304 x 208)');

kill TERM => $pid;
close $srv;
done_testing;

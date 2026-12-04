use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use MIME::Base64 qw(decode_base64 encode_base64);
use Time::HiRes qw(sleep time);

# bin/rocm-inference-server --qwen-image DIR: qwen-image-2.1 on /v1/images/generations (text to image, an RGBA PNG). Checked: the
# listing (kind image, unloaded until its first request), the refusals (no prompt, a size that is not a multiple of 32, steps out of
# range), an image made while the server answers other requests (the answer waits in a pull response; /health answers meanwhile; a
# second image is refused with 429), the PNG (RGBA, the size asked), the b64_json answer, the model loaded afterwards. Needs the ComfyUI
# models directory with the Qwen-Image 2.1 files (ROCM_INFERENCE_TEST_QWENIMAGE21=DIR, as --qwen-image takes it: diffusion_models/,
# text_encoders/ with tokenizer.json, vae/); about two minutes (the model's registration, two small images). Also the edit
# (POST /v1/images/edits: a 32 x 32 picture, 4 steps at 256 x 256).
my $dirq = $ENV{ROCM_INFERENCE_TEST_QWENIMAGE21};
plan skip_all => 'set ROCM_INFERENCE_TEST_QWENIMAGE21 (the --qwen-image directory) to run' unless $dirq && -d $dirq;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };

my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/qi.sock";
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
sub png_info {  # (width, height, colour type) of a PNG's IHDR, or ()
    my ($png) = @_;
    return () unless defined $png && length $png > 33 && substr($png, 0, 8) eq "\x89PNG\r\n\x1a\n" && substr($png, 12, 4) eq 'IHDR';
    return (unpack('N', substr($png, 16, 4)), unpack('N', substr($png, 20, 4)), ord substr($png, 25, 1));
}

my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--qwen-image', $dirq, '--listen', $sock, '--nolog';
die "cannot start the server: $!" unless $pid;
for (1 .. 600) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server with --qwen-image listens') or BAIL_OUT('no server');

my ($st, $body) = http(GET => '/v1/models?kind=image');
my ($m) = grep { $_->{id} eq 'qwen-image-2.1' } eval { @{ $J->decode($body)->{data} } };
ok($m, 'qwen-image-2.1 is listed') or diag $body;
is($m && $m->{status}{value}, 'unloaded', 'unloaded until its first request');
ok($m && $m->{description} && $m->{usage} && $m->{parameters}{steps}, 'its purpose, usage and parameters');

($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-2.1' });
is($st, 400, 'no prompt: refused') or diag $body;
($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-2.1', prompt => 'x', size => '300x300' });
is($st, 400, 'a size that is not a multiple of 32: refused') or diag $body;
like($body // '', qr/multiples of 32/, 'with the reason');
($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-2.1', prompt => 'x', steps => 0 });
is($st, 400, 'steps 0: refused') or diag $body;

# the model's load (about 20 s here: the registration of its files) is the first image's; a warm-up takes it before the timed part
($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-2.1', prompt => 'warm up', size => '256x256', steps => 1 });
is($st, 200, 'a warm-up image (the model loads)') or diag substr($body // '', 0, 300);

# an image while the server serves the others
my $t0 = time;
my $c = send_req(POST => '/v1/images/generations', { model => 'qwen-image-2.1', prompt => 'a red cube on a wooden table, soft studio light',
                                                     size => '256x256', steps => 4, seed => 1, response_format => 'png' });
sleep 1;
my $th = time;
($st, $body) = http(GET => '/health');
is($st, 200, 'the server answers while the image is made');
ok(time - $th < 3, sprintf('  at once (%.2f s)', time - $th));
($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-2.1', prompt => 'a blue ball', size => '256x256', steps => 1 });
is($st, 429, 'a second image meanwhile: 429') or diag "$st: " . ($body // '');
my ($ist, $img, $head) = read_res($c);
is($ist, 200, sprintf('the image (%.0f s with the load)', time - $t0)) or diag substr($img // '', 0, 300);
like($head // '', qr{^Content-Type: image/png}mi, 'as image/png');
my ($w, $h, $ct) = png_info($img);
is_deeply([$w, $h, $ct], [256, 256, 6], 'a PNG of 256 x 256, RGBA (colour type 6)');

# the b64_json answer, the model now loaded
($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-2.1', prompt => 'a blue ball', size => '256x256', steps => 2, seed => 2 });
is($st, 200, 'a second image after the first') or diag substr($body // '', 0, 300);
my $b64 = eval { $J->decode($body)->{data}[0]{b64_json} };
my ($w2, $h2) = png_info(defined $b64 ? decode_base64($b64) : undef);
is_deeply([$w2, $h2], [256, 256], 'b64_json: the PNG in data[0].b64_json');
($st, $body) = http(GET => '/v1/models/qwen-image-2.1');
is(eval { $J->decode($body)->{status}{value} }, 'loaded', 'the model is loaded now');

# the edit (POST /v1/images/edits): the picture in base64 and the prompt; the answer keeps the picture's shape (the size is the pixel
# budget, here 256 x 256 for a square picture)
my $square = png_square(32);
($st, $body) = http(POST => '/v1/images/edits', { prompt => 'make the square blue' });
is($st, 400, 'an edit without a picture: refused') or diag $body;
like($body // '', qr/'image' is required/, 'with the reason');
($st, $body) = http(POST => '/v1/images/edits', { model => 'z-image-turbo', prompt => 'x', image => encode_base64($square, '') });
is($st, 400, 'an edit with another model: refused');
($st, $body) = http(POST => '/v1/images/edits', { prompt => 'make the square blue', image => encode_base64($square, ''), size => '300x300' });
is($st, 400, 'a size that is not a multiple of 32: refused');
($st, $body) = http(POST => '/v1/images/edits', { prompt => 'make the square blue', image => 'not a picture at all!', size => '256x256' });
is($st, 400, 'a picture that is not base64 PNG/JPEG: refused') or diag substr($body // '', 0, 200);
($st, $body) = http(POST => '/v1/images/edits', { prompt => 'make the square blue', image => encode_base64($square, ''),
                                                  size => '256x256', steps => 4, seed => 5 });
is($st, 200, 'an edit') or diag substr($body // '', 0, 300);
my $e64 = eval { $J->decode($body)->{data}[0]{b64_json} };
my ($ew, $eh, $ect) = png_info(defined $e64 ? decode_base64($e64) : undef);
is_deeply([$ew, $eh, $ect], [256, 256, 6], 'the edit: a PNG of 256 x 256, RGBA');

# an image job (POST /v1/images/jobs): the model is qwen-image-2.1 by default; it runs once the device is free, and its answer is
# the b64 JSON; qwen-image-1 is not served here (503)
($st, $body) = http(POST => '/v1/images/jobs', { prompt => 'a blue ball', size => '256x256', steps => 1, seed => 7 });
is($st, 202, 'a job: 202 at once') or diag $body;
my $job = eval { $J->decode($body) } // {};
is($job->{model}, 'qwen-image-2.1', '  its model (the default)');
my $jdone = wait_job($job->{id}, 120);
is($jdone->{status}, 'completed', '  it completes') or diag $J->encode($jdone);
($st, $body) = http(GET => "/v1/images/jobs/$job->{id}/content");
my $jb64 = eval { $J->decode($body)->{data}[0]{b64_json} };
is_deeply([png_info(defined $jb64 ? decode_base64($jb64) : undef)], [256, 256, 6], '  its content: a PNG of 256 x 256, RGBA');
($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-1', prompt => 'x' });
is($st, 503, 'qwen-image-1 is not served here: 503') or diag $body;

kill TERM => $pid;
close $srv;
done_testing;

sub job_state {  # (status, the job's JSON) of the image job ID
    my ($id) = @_;
    my ($st, $body) = http(GET => "/v1/images/jobs/$id");
    return ($st, eval { $J->decode($body) } // {});
}
sub wait_job {  # the job's JSON once it is neither queued nor running (or $secs have passed)
    my ($id, $secs) = @_;
    my $until = time + $secs;
    my (undef, $j) = job_state($id);
    while (($j->{status} // '') =~ /\A(?:queued|in_progress)\z/ && time < $until) {
        sleep 0.5;
        (undef, $j) = job_state($id);
    }
    return $j;
}
sub png_square {  # an RGBA PNG of $n x $n: a red square on white (the picture of the edit)
    my ($n) = @_;
    require Compress::Zlib;
    my $raw = '';
    for my $y (0 .. $n - 1) {
        $raw .= "\0";
        for my $x (0 .. $n - 1) {
            $raw .= ($x >= $n / 4 && $x < 3 * $n / 4 && $y >= $n / 4 && $y < 3 * $n / 4) ? "\xff\x00\x00\xff" : "\xff\xff\xff\xff";
        }
    }
    my $chunk = sub { my ($type, $data) = @_; pack('N', length $data) . $type . $data . pack('N', Compress::Zlib::crc32($type . $data)) };
    return "\x89PNG\r\n\x1a\n" . $chunk->('IHDR', pack('NNCCCCC', $n, $n, 8, 6, 0, 0, 0))
         . $chunk->('IDAT', Compress::Zlib::compress($raw)) . $chunk->('IEND', '');
}

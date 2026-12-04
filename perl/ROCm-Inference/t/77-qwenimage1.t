use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use MIME::Base64 qw(decode_base64);
use Time::HiRes qw(sleep time);

# bin/rocm-inference-server --models-dir DIR with DIR/qwen-image-1/ (the ComfyUI files of Qwen-Image 1: diffusion_models/, text_encoders/
# with the Qwen2.5-VL tokenizer, vae/): qwen-image-1 on /v1/images/generations (text to image with true CFG, an RGB PNG). Checked: the
# listing (kind image, unloaded until its first request), the refusals (no prompt, a size that is not a multiple of 16, cfg and steps out
# of range), an image made while the server answers other requests (the answer waits in a pull response; /health answers meanwhile; a
# second image is refused with 429), the PNG (RGB, the size asked), the b64_json answer at 256 x 256 and at 512 x 512 (cfg 1: no negative
# pass), the model loaded afterwards, the image jobs (queued behind a synchronous image, completed with the b64 JSON and with the PNG,
# listed, one cancelled while it runs, the refusals: an edit, another model, qwen-image-2.1 not served, an unknown id).
# ROCM_INFERENCE_TEST_QWENIMAGE1=DIR (the models directory; /models in the container) runs it: about
# a minute (the model's registration and a few steps; a step at 512 x 512 takes about 11 s with cfg above 1).
my $dirq = $ENV{ROCM_INFERENCE_TEST_QWENIMAGE1};
plan skip_all => 'set ROCM_INFERENCE_TEST_QWENIMAGE1 (a models directory with qwen-image-1/) to run'
    unless $dirq && -f "$dirq/qwen-image-1/diffusion_models/qwen_image_fp8_e4m3fn.safetensors";
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };

my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/qi1.sock";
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

my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--models-dir', $dirq, '--listen', $sock, '--nolog';
die "cannot start the server: $!" unless $pid;
for (1 .. 600) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server with --models-dir listens') or BAIL_OUT('no server');

my ($st, $body) = http(GET => '/v1/models?kind=image');
my ($m) = grep { $_->{id} eq 'qwen-image-1' } eval { @{ $J->decode($body)->{data} } };
ok($m, 'qwen-image-1 is listed') or diag $body;
is($m && $m->{status}{value}, 'unloaded', 'unloaded until its first request');
ok($m && $m->{description} && $m->{usage} && $m->{parameters}{cfg}, 'its purpose, usage and parameters (cfg among them)');

($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-1' });
is($st, 400, 'no prompt: refused') or diag $body;
($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-1', prompt => 'x', size => '300x300' });
is($st, 400, 'a size that is not a multiple of 16: refused') or diag $body;
like($body // '', qr/multiples of 16/, 'with the reason');
($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-1', prompt => 'x', steps => 0 });
is($st, 400, 'steps 0: refused') or diag $body;
($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-1', prompt => 'x', cfg => 30 });
is($st, 400, 'cfg 30: refused') or diag $body;
like($body // '', qr/cfg: a number from 1 to 20/, 'with the reason');

# the model's load (the registration of its files) is the first image's; a warm-up takes it before the timed part
($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-1', prompt => 'warm up', size => '256x256', steps => 1 });
is($st, 200, 'a warm-up image (the model loads)') or diag substr($body // '', 0, 300);

# an image while the server serves the others (cfg 4: the negative prompt " " by default; the answer is the PNG itself)
my $t0 = time;
my $c = send_req(POST => '/v1/images/generations', { model => 'qwen-image-1', prompt => 'a red square on a blue background',
                                                     size => '256x256', steps => 4, seed => 1, response_format => 'png' });
sleep 1;
my $th = time;
($st, $body) = http(GET => '/health');
is($st, 200, 'the server answers while the image is made');
ok(time - $th < 3, sprintf('  at once (%.2f s)', time - $th));
($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-1', prompt => 'a blue ball', size => '256x256', steps => 1 });
is($st, 429, 'a second image meanwhile: 429') or diag "$st: " . ($body // '');
my ($ist, $img, $head) = read_res($c);
is($ist, 200, sprintf('the image (%.0f s with the load)', time - $t0)) or diag substr($img // '', 0, 300);
like($head // '', qr{^Content-Type: image/png}mi, 'as image/png');
my ($w, $h, $ct) = png_info($img);
is_deeply([$w, $h, $ct], [256, 256, 2], 'a PNG of 256 x 256, RGB (colour type 2)');

# the b64_json answer at 512 x 512 (cfg 1: one pass a step, no negative prompt)
($st, $body) = http(POST => '/v1/images/generations', { model => 'qwen-image-1', prompt => 'a blue ball', size => '512x512', steps => 2,
                                                       seed => 2, cfg => 1, negative_prompt => 'blurry' });
is($st, 200, 'a 512 x 512 image at cfg 1') or diag substr($body // '', 0, 300);
my $b64 = eval { $J->decode($body)->{data}[0]{b64_json} };
my ($w2, $h2, $c2) = png_info(defined $b64 ? decode_base64($b64) : undef);
is_deeply([$w2, $h2, $c2], [512, 512, 2], 'b64_json: the PNG in data[0].b64_json, 512 x 512');

# the model loaded afterwards
($st, $body) = http(GET => '/v1/models/qwen-image-1');
is(eval { $J->decode($body)->{status}{value} }, 'loaded', 'the model is loaded now');

# the image jobs: a job queued behind a synchronous image (the device is shared), run once it is free; its answer as b64 JSON
my $sync = send_req(POST => '/v1/images/generations', { model => 'qwen-image-1', prompt => 'a yellow star', size => '256x256',
                                                       steps => 4, seed => 3, response_format => 'png' });
sleep 1;
($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-1', prompt => 'a green cube', size => '256x256', steps => 2,
                                                 seed => 4, cfg => 2, negative_prompt => 'dark' });
is($st, 202, 'a job: 202 at once') or diag $body;
my $job = eval { $J->decode($body) } // {};
is($job->{status}, 'queued', 'behind the synchronous image: queued') or diag $body;
is($job->{position}, 1, '  at position 1');
is($job->{model}, 'qwen-image-1', '  its model is qwen-image-1');
is($job->{options}{cfg}, 2, '  its cfg');
is($job->{options}{negative_prompt}, 'dark', '  its negative prompt');
my ($sst, $simg) = read_res($sync);
is($sst, 200, 'the synchronous image is done') or diag substr($simg // '', 0, 300);
my $done = wait_job($job->{id}, 120);
is($done->{status}, 'completed', 'the job runs once the device is free, and completes') or diag $J->encode($done);
($st, $body) = http(GET => "/v1/images/jobs/$job->{id}/content");
is($st, 200, '  its content') or diag substr($body // '', 0, 300);
my $cb64 = eval { $J->decode($body)->{data}[0]{b64_json} };
is_deeply([png_info(defined $cb64 ? decode_base64($cb64) : undef)], [256, 256, 2], '  b64_json: a PNG of 256 x 256, RGB');

# a PNG job, its content as image/png; the list has it first (the newest first), and the first job after it
($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-1', prompt => 'a violet cone', size => '256x256', steps => 1,
                                                 seed => 5, cfg => 1, response_format => 'png' });
is($st, 202, 'a PNG job: 202') or diag $body;
my $pjob = eval { $J->decode($body)->{id} };
is(wait_job($pjob, 120)->{status}, 'completed', '  completed');
my $phead;
($st, $body, $phead) = http(GET => "/v1/images/jobs/$pjob/content");
like($phead // '', qr{^Content-Type: image/png}mi, '  its content as image/png');
is_deeply([png_info($body)], [256, 256, 2], '  a PNG of 256 x 256, RGB');
($st, $body) = http(GET => '/v1/images/jobs');
my @ids = eval { map { $_->{id} } @{ $J->decode($body)->{data} } };
is($ids[0], $pjob, 'the list: the newest job first');
ok((grep { $_ eq $job->{id} } @ids), '  and the first job');

# a job cancelled while it runs: it ends cancelled after its current step, and its content is refused
($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-1', prompt => 'a long road', size => '256x256', steps => 100,
                                                 seed => 6 });
my $cjob = eval { $J->decode($body)->{id} };
sleep 1;
($st, $body) = http(DELETE => "/v1/images/jobs/$cjob");
is($st, 200, 'a running job: DELETE asks it to stop') or diag $body;
my $cdone = wait_job($cjob, 120);
is($cdone->{status}, 'cancelled', 'it ends cancelled, after its current step') or diag $J->encode($cdone);
($st, $body) = http(GET => "/v1/images/jobs/$cjob/content");
is($st, 409, '  its content is refused: 409') or diag $body;

# the refusals: an edit (qwen-image-1 makes none), another model, qwen-image-2.1 not served here, an unknown job; the version's feature
($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-1', prompt => 'x', image => 'aGk=' });
is($st, 400, 'an edit with qwen-image-1: 400') or diag $body;
($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-9', prompt => 'x' });
is($st, 400, 'another model: 400') or diag $body;
($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-2.1', prompt => 'x' });
is($st, 503, 'qwen-image-2.1 is not served here: 503') or diag $body;
($st, $body) = http(GET => '/v1/images/jobs/img_0_0');
is($st, 404, 'an unknown job: 404');
($st, $body) = http(GET => '/v1/version');
ok(eval { $J->decode($body)->{features}{image_jobs} }, 'the version lists image_jobs');

kill TERM => $pid;
close $srv;
done_testing;

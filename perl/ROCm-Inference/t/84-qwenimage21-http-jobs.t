use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use MIME::Base64 qw(decode_base64 encode_base64);
use Time::HiRes qw(sleep time);

# bin/rocm-inference-server --qwen-image DIR: qwen-image-2.1's image jobs over HTTP (POST /v1/images/jobs, GET /v1/images/jobs/ID and its
# content, DELETE /v1/images/jobs/ID). Checked: an edit as a job (POST with an "image": 202, completed, its content a 256 x 256 RGBA PNG,
# and the same bytes as the synchronous POST /v1/images/edits with the same body); a running job cancelled by DELETE (it ends cancelled,
# its content refused with 409); a queued job cancelled by DELETE at once (it never runs, though the job before it completes); a
# completed job's DELETE refused with 409 (it stays completed). Needs the ComfyUI models directory with the Qwen-Image 2.1 files
# (ROCM_INFERENCE_TEST_QWENIMAGE21=DIR, as t/73: diffusion_models/, text_encoders/ with tokenizer.json, vae/); about two minutes (the
# model's registration, small images of 2 and 8 steps at 256 x 256).
my $dirq = $ENV{ROCM_INFERENCE_TEST_QWENIMAGE21};
plan skip_all => 'set ROCM_INFERENCE_TEST_QWENIMAGE21 (the --qwen-image directory) to run' unless $dirq && -d $dirq;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };

my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/qij.sock";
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
sub ended {  # the job's JSON is not queued or running
    my ($j) = @_;
    return ($j->{status} // '') !~ /\A(?:queued|in_progress)\z/;
}
sub wait_until {  # the job's JSON once $ok says so (or $secs have passed: its last state then)
    my ($id, $ok, $secs) = @_;
    my $until = time + $secs;
    my (undef, $j) = job_state($id);
    while (!$ok->($j) && time < $until) {
        sleep 0.2;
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

my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--qwen-image', $dirq, '--listen', $sock, '--nolog';
die "cannot start the server: $!" unless $pid;
for (1 .. 600) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server with --qwen-image listens') or BAIL_OUT('no server');

# (a) an edit as a job, and the synchronous edit with the same body (the model loads with the first job: the wait allows for it)
my $square = png_square(32);
my %edit = (model => 'qwen-image-2.1', prompt => 'make the square blue', image => encode_base64($square, ''), size => '256x256',
            steps => 2, seed => 5);
my ($st, $body) = http(POST => '/v1/images/jobs', { %edit });
is($st, 202, 'an edit as a job: 202 at once') or diag substr($body // '', 0, 300);
my $ej = eval { $J->decode($body) } // {};
is($ej->{model}, 'qwen-image-2.1', '  its model');
ok(($ej->{options} // {})->{edit}, '  it is an edit (options.edit)');
is_deeply([ map { ($ej->{options} // {})->{$_} } qw(size steps seed) ], ['256x256', 2, 5], '  its size, steps and seed');
my $edone = wait_until($ej->{id}, \&ended, 300);
is($edone->{status}, 'completed', '  it completes') or diag $J->encode($edone);
($st, $body) = http(GET => "/v1/images/jobs/$ej->{id}/content");
is($st, 200, '  its content') or diag substr($body // '', 0, 300);
my $eb64 = eval { $J->decode($body)->{data}[0]{b64_json} };
my $ejpng = defined $eb64 ? decode_base64($eb64) : undef;
is_deeply([ png_info($ejpng) ], [256, 256, 6], '  a PNG of 256 x 256, RGBA (colour type 6)');

($st, $body) = http(POST => '/v1/images/edits', { %edit });
is($st, 200, 'the same edit, synchronous: 200') or diag substr($body // '', 0, 300);
my $sb64 = eval { $J->decode($body)->{data}[0]{b64_json} };
ok(defined $ejpng && defined $sb64 && decode_base64($sb64) eq $ejpng, 'the synchronous edit gives the same bytes as the job');

# (b) a running job cancelled by DELETE: it answers 200 while it runs, ends cancelled (after its current step), and its content is refused
($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-2.1', prompt => 'a long road at dusk', size => '256x256',
                                                 steps => 8, seed => 6 });
is($st, 202, 'a running job (8 steps): 202') or diag substr($body // '', 0, 300);
my $rid = eval { $J->decode($body)->{id} };
my $rs = wait_until($rid, sub { $_[0]{status} eq 'in_progress' || ended($_[0]) }, 300);
is($rs->{status}, 'in_progress', '  it runs') or diag $J->encode($rs);
($st, $body) = http(DELETE => "/v1/images/jobs/$rid");
is($st, 200, '  DELETE of the running job: 200') or diag substr($body // '', 0, 300);
my $rd = wait_until($rid, \&ended, 120);
is($rd->{status}, 'cancelled', '  it ends cancelled') or diag $J->encode($rd);
($st, $body) = http(GET => "/v1/images/jobs/$rid/content");
is($st, 409, '  its content is refused: 409') or diag substr($body // '', 0, 300);
like($body // '', qr/"error"/, '  with the error body');

# (c) a queued job cancelled by DELETE at once: the second job waits behind the first one (one image at a time), is cancelled
# while it waits, and never runs; the first one completes
($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-2.1', prompt => 'a green cube', size => '256x256', steps => 8,
                                                 seed => 7 });
is($st, 202, 'a job of 8 steps, the device free: 202') or diag substr($body // '', 0, 300);
my $xid = eval { $J->decode($body)->{id} };
($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-2.1', prompt => 'a yellow cone', size => '256x256', steps => 2,
                                                 seed => 8 });
is($st, 202, 'a second job while the first runs: 202') or diag substr($body // '', 0, 300);
my $yj = eval { $J->decode($body) } // {};
is($yj->{status}, 'queued', '  it is queued') or diag substr($body // '', 0, 300);
is($yj->{position}, 1, '  at position 1');
($st, $body) = http(DELETE => "/v1/images/jobs/$yj->{id}");
is($st, 200, '  DELETE of the queued job: 200') or diag substr($body // '', 0, 300);
is(eval { $J->decode($body)->{status} }, 'cancelled', '  it is cancelled at once') or diag substr($body // '', 0, 300);
my $xdone = wait_until($xid, \&ended, 300);
is($xdone->{status}, 'completed', '  the first job completes') or diag $J->encode($xdone);
my (undef, $ys) = job_state($yj->{id});
is($ys->{status}, 'cancelled', '  the cancelled job still is cancelled after that: it never ran') or diag $J->encode($ys);
is($ys->{seconds}, 0, '  it ran for no seconds');
($st, $body) = http(GET => "/v1/images/jobs/$yj->{id}/content");
is($st, 409, '  its content is refused: 409');

# the prompt's limit: 2000 characters are taken and make an image, one more is refused
my $long = substr('a detailed workbench with tools, wires and a small lamp, ' x 40, 0, 2000);
for my $path ('/v1/images/jobs', '/v1/images/generations', '/v1/images/edits') {
    my %b = (model => 'qwen-image-2.1', prompt => "${long}x", size => '256x256', steps => 2, seed => 9);
    ($st, $body) = http(POST => $path, { %b, ($path =~ /edits/ ? (image => $edit{image}) : ()) });
    is($st, 400, "$path: a prompt of 2001 characters: 400");
    like($body // '', qr/prompt: at most 2000 characters/, '  with the limit');
}
($st, $body) = http(POST => '/v1/images/jobs', { model => 'qwen-image-2.1', prompt => $long, size => '256x256', steps => 2, seed => 9 });
is($st, 202, 'a prompt of 2000 characters: 202') or diag substr($body // '', 0, 300);
my $ldone = wait_until(eval { $J->decode($body)->{id} } // '', \&ended, 300);
is($ldone->{status}, 'completed', '  its image is made') or diag $J->encode($ldone);

# (d) a completed job cannot be cancelled: DELETE answers 409 (the reason given), and the job stays completed
($st, $body) = http(DELETE => "/v1/images/jobs/$xid");
is($st, 409, 'DELETE of the completed job: 409') or diag substr($body // '', 0, 300);
like($body // '', qr/only a queued or running one is cancelled/, '  with the reason');
my (undef, $xs) = job_state($xid);
is($xs->{status}, 'completed', '  it stays completed');
($st, $body) = http(DELETE => "/v1/images/jobs/$ej->{id}");
is($st, 409, 'DELETE of the completed edit job: 409') or diag substr($body // '', 0, 300);
($st, $body) = http(GET => "/v1/images/jobs/$ej->{id}/content");
is($st, 200, '  its content is still served') or diag substr($body // '', 0, 300);

kill TERM => $pid;
close $srv;
done_testing;

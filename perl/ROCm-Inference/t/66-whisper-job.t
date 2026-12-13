use strict;
use warnings;
use Test::More;

use Time::HiRes qw(sleep);

# The speech recognizer on its background thread (ROCm::Inference::Whisper: start, poll, take): the same text as the synchronous
# transcribe, one job at a time (a second start while one runs answers 0), a failure (a file that is not a WAV) kept for take, a
# job after a failure, a cancel (and a job after it), and the close of a model with a running job. Needs the same files as t/64-audio.t: ROCM_INFERENCE_TEST_WHISPER (a Whisper GGUF) and ROCM_INFERENCE_TEST_WAV
# (the clip of the speech); a few seconds.
my $gguf = $ENV{ROCM_INFERENCE_TEST_WHISPER};
my $wav = $ENV{ROCM_INFERENCE_TEST_WAV};
plan skip_all => 'set ROCM_INFERENCE_TEST_WHISPER and ROCM_INFERENCE_TEST_WAV to run' unless $gguf && -f $gguf && $wav && -f $wav;
require ROCm::Inference;

my $audio = do { open my $fh, '<:raw', $wav or die "$wav: $!"; local $/; <$fh> };
my $w = ROCm::Inference::whisper_load($gguf);

my ($want, $n) = $w->transcribe($audio, language => 'en');
ok(length $want, 'the synchronous transcription has text') or diag $want;

ok(!eval { $w->take; 1 }, 'take before any start dies');
like($@, qr/no finished transcription/, 'and says so');

is($w->start($audio, language => 'en'), 1, 'a start begins the job');
is($w->start($audio, language => 'en'), 0, 'a second start while it runs answers 0');
my $polls = 0;
while ($w->poll == 0) { $polls++; sleep 0.01 }
is($w->poll, 1, 'the job is done');
my ($text, $tokens) = $w->take;
is($text, $want, 'the job text is the synchronous text') or diag $text;
is($tokens, $n, 'and its token count is the synchronous one');
ok(!eval { $w->take; 1 }, 'a taken job is gone');
is($w->poll, 2, 'nothing is left: poll says none');

ok(!eval { $w->start('', language => 'en'); 1 }, 'an empty audio is refused at once');
like($@, qr/the audio is empty/, 'and says so');

is($w->start('not a WAV file at all', language => 'en'), 1, 'a bad WAV starts (it is decoded on the thread)');
$polls = 0;
while ($w->poll == 0) { $polls++; sleep 0.01 }
is($w->poll, -1, 'a bad WAV fails');
ok(!eval { $w->take; 1 }, 'take dies with the failure');
like($@, qr/WAV/, 'and names it');

is($w->start($audio, language => 'en'), 1, 'a good job after a failure starts');
while ($w->poll == 0) { sleep 0.01 }
my ($again) = $w->take;
is($again, $want, 'and its text is the same');

# A cancel: the clip's samples repeated 50 times (293 s, about ten windows of the long form; about 31 s to transcribe, 2026-12-13)
# stop at the next token or window (the first window's encoder has no check: 0.3 s), fail with "cancelled", and the next job starts
# clear. The model's close cancels a running job too, so it does not wait for the whole clip.
is($w->cancel, 0, 'a cancel with nothing running answers 0');
my $long = long_wav($audio, 50);
is($w->start($long, language => 'en'), 1, 'a long job starts');
sleep 0.5;
my $t0 = Time::HiRes::time();
is($w->cancel, 1, 'a cancel while it runs answers 1');
while ($w->poll == 0) { sleep 0.01 }
my $took = Time::HiRes::time() - $t0;
is($w->poll, -1, 'the cancelled job fails');
cmp_ok($took, '<', 3, 'soon after the cancel');
ok(!eval { $w->take; 1 }, 'take dies');
like($@, qr/the transcription was cancelled/, 'and says it was cancelled');
is($w->cancel, 0, 'nothing runs after it');
is($w->start($audio, language => 'en'), 1, 'a job after a cancel starts');
while ($w->poll == 0) { sleep 0.01 }
my ($after) = $w->take;
is($after, $want, 'and runs to its end: the same text');

is($w->start($long, language => 'en'), 1, 'another long job starts');
sleep 0.5;
$t0 = Time::HiRes::time();
undef $w;  # the model closes: its running job is cancelled first
cmp_ok(Time::HiRes::time() - $t0, '<', 3, 'the model closes soon, its job cancelled');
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

use strict;
use warnings;
use Test::More;

use Time::HiRes qw(sleep);

# The speech recognizer on its background thread (ROCm::Inference::Whisper: start, poll, take): the same text as the synchronous
# transcribe, one job at a time (a second start while one runs answers 0), a failure (a file that is not a WAV) kept for take, and a
# job after a failure. Needs the same files as t/64-audio.t: ROCM_INFERENCE_TEST_WHISPER (a Whisper GGUF) and ROCM_INFERENCE_TEST_WAV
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

undef $w;  # the model closes once its thread is done (nothing runs now)
ok(1, 'the model closes');
done_testing;

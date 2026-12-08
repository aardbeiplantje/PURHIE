use strict;
use warnings;
use Test::More;

use Time::HiRes qw(sleep);

# The live speech model (ROCm::Inference::Nemotron and its streams) on the GPU: a clip fed in 80 ms pieces gives the same committed
# text as the same clip pushed whole, the pushes run on the model's thread (one at a time: a second start while one runs answers 0),
# a take before any push dies, and a piece of odd length is refused. Needs ROCM_INFERENCE_TEST_NEMOTRON (the F32 GGUF of
# rocm-convert) and ROCM_INFERENCE_TEST_NEMOTRON_WAV (a 16-bit mono WAV at 16 kHz); a few seconds.
my $gguf = $ENV{ROCM_INFERENCE_TEST_NEMOTRON};
my $wav = $ENV{ROCM_INFERENCE_TEST_NEMOTRON_WAV};
plan skip_all => 'set ROCM_INFERENCE_TEST_NEMOTRON and ROCM_INFERENCE_TEST_NEMOTRON_WAV to run' unless $gguf && -f $gguf && $wav && -f $wav;
require ROCm::Inference;

# the PCM16 samples: the WAV's data chunk (the file is 16 kHz mono 16-bit PCM, as the test clip is)
my $pcm = do {
    open my $fh, '<:raw', $wav or die "$wav: $!";
    local $/;
    my $bytes = <$fh>;
    my $at = index($bytes, 'data');
    die "$wav: no data chunk\n" if $at < 0;
    substr($bytes, $at + 8);  # the chunk's name and its size
};
ok(length $pcm > 32000, 'the clip has audio') or diag length $pcm;

my $m = ROCm::Inference::nemotron_load($gguf);
my $piece = 2560;  # 80 ms of 16 kHz PCM16 (1280 samples)

# the stream fed in pieces; each push is taken before the next. Returns the stream, and the events it reported (their ids, in order).
# window: the revision tier's window in encoder frames (0, off, by default)
sub fed_in_pieces {
    my ($m, $la, $pcm, $window) = @_;
    my $s = $m->stream($la, revise_window => $window // 0);
    my @ids;
    my @frames;
    for (my $pos = 0; $pos < length $pcm; $pos += $piece) {
        my $part = substr($pcm, $pos, $piece);
        my $final = $pos + $piece >= length $pcm;
        die "a push did not start\n" unless $s->start($part, final => $final) == 1;
        sleep 0.001 while $s->job == 0;
        $s->take;
        for my $e ($s->events) {
            push @ids, $e->[0];
            push @frames, $e->[1];
        }
    }
    return ($s, \@ids, \@frames);
}

my ($s, $ids, $frames) = fed_in_pieces($m, 1, $pcm);
my $text = $s->text;
ok(length $text, 'the streamed text is not empty') or diag $text;
is($s->ended, 1, 'the stream has ended after its final piece');
ok(@$ids > 0, 'the events reported the committed tokens');
is(scalar(@$ids), scalar(@$frames), 'each event has its token and its frame');
my @sorted = sort { $a <=> $b } @$frames;
is_deeply($frames, \@sorted, 'the frames are in order');
ok($s->frames > 0, 'the stream decoded its encoder frames');

# the same clip pushed whole: one push, final
my $whole = $m->stream(1);
die "a whole push did not start\n" unless $whole->start($pcm, final => 1) == 1;
sleep 0.001 while $whole->job == 0;
$whole->take;
is($whole->text, $text, 'the text of the clip fed in 80 ms pieces is the text of the clip pushed whole');

# the jobs: a take with none running dies; a second start while a push runs answers 0; an odd piece is refused
my $j = $m->stream(1);
ok(!eval { $j->take; 1 }, 'a take before any push dies');
like($@, qr/no finished push/, 'and says so');
ok(!eval { $j->start("\x01", final => 0); 1 }, 'a piece of odd length is refused');
like($@, qr/not PCM16/, 'and says so');
is($j->start(substr($pcm, 0, 32000), final => 0), 1, 'a push of one second starts');
is($j->start(substr($pcm, 32000, $piece), final => 0), 0, 'a second start while it runs answers 0');
sleep 0.001 while $j->job == 0;
is($j->job, 1, 'the push is done');
$j->take;
is($j->job, 2, 'and once taken there is none left');
ok($j->frames > 0, 'the pushed second decoded frames');

# the revision tier (a 32 s window, 400 frames): the committed text is final and the events carry it; fed in pieces or pushed whole,
# the same text; and nothing is tentative once the final piece is in
my ($r, $rids, $rframes) = fed_in_pieces($m, 1, $pcm, 400);
my $rtext = $r->text;
ok(length $rtext, 'with the revision tier the committed text is not empty') or diag $rtext;
is($r->tentative, '', 'and nothing is tentative once the final piece is in');
is($r->ended, 1, 'the revised stream has ended');
my @rsorted = sort { $a <=> $b } @$rframes;
is_deeply($rframes, \@rsorted, 'the revised events come in frame order');
my $rwhole = $m->stream(1, revise_window => 400);
die "a revised whole push did not start\n" unless $rwhole->start($pcm, final => 1) == 1;
sleep 0.001 while $rwhole->job == 0;
$rwhole->take;
is($rwhole->text, $rtext, 'the revised text of the clip in pieces is the revised text pushed whole');
ok(!eval { $m->stream(1, revise_window => 4); 1 }, 'a revision window shorter than the offline pass\'s chunk is refused');

done_testing;

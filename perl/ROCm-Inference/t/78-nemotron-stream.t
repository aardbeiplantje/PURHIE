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
my $la = $m->stream_lookahead;  # the stream's default look-ahead (1 for the English model, 3 for the successor)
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

my ($s, $ids, $frames) = fed_in_pieces($m, $la, $pcm);
my $text = $s->text;
ok(length $text, 'the streamed text is not empty') or diag $text;
is($s->ended, 1, 'the stream has ended after its final piece');
ok(@$ids > 0, 'the events reported the committed tokens');
is(scalar(@$ids), scalar(@$frames), 'each event has its token and its frame');
my @sorted = sort { $a <=> $b } @$frames;
is_deeply($frames, \@sorted, 'the frames are in order');
ok($s->frames > 0, 'the stream decoded its encoder frames');

# the same clip pushed whole: one push, final
my $whole = $m->stream($la);
die "a whole push did not start\n" unless $whole->start($pcm, final => 1) == 1;
sleep 0.001 while $whole->job == 0;
$whole->take;
is($whole->text, $text, 'the text of the clip fed in 80 ms pieces is the text of the clip pushed whole');

# the jobs: a take with none running dies; a second start while a push runs answers 0; an odd piece is refused
my $j = $m->stream($la);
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
my ($r, $rids, $rframes) = fed_in_pieces($m, $la, $pcm, 400);
my $rtext = $r->text;
ok(length $rtext, 'with the revision tier the committed text is not empty') or diag $rtext;
is($r->tentative, '', 'and nothing is tentative once the final piece is in');
is($r->ended, 1, 'the revised stream has ended');
my @rsorted = sort { $a <=> $b } @$rframes;
is_deeply($rframes, \@rsorted, 'the revised events come in frame order');
my $rwhole = $m->stream($la, revise_window => 400);
die "a revised whole push did not start\n" unless $rwhole->start($pcm, final => 1) == 1;
sleep 0.001 while $rwhole->job == 0;
$rwhole->take;
is($rwhole->text, $rtext, 'the revised text of the clip in pieces is the revised text pushed whole');
ok(!eval { $m->stream($la, revise_window => $m->default_lookahead); 1 }, 'a revision window shorter than the offline pass\'s chunk is refused');

# L5, the word events: fed in pieces, the events replayed in order give the stream's words; they are the committed text once the
# stream has ended, every word is final, the starts do not go back, and the replayed words are the words the object holds. Both with
# the revision tier (400 frames) and without it (0).
sub words_fed {  # the stream, its word object and the events of each push
    my ($m, $la, $pcm, $window) = @_;
    my $s = $m->stream($la, revise_window => $window);
    my $w = ROCm::Inference::Nemotron::Words->new($m, $window > 0);
    my @ev;
    for (my $pos = 0; $pos < length $pcm; $pos += $piece) {
        my $part = substr($pcm, $pos, $piece);
        my $final = $pos + $piece >= length $pcm;
        die "a push did not start\n" unless $s->start($part, final => $final) == 1;
        sleep 0.001 while $s->job == 0;
        $s->take;
        my @pairs = $s->events;
        push @ev, $w->update(\@pairs, [ $s->tentative_tokens ], $s->ended ? 1 : 0);
    }
    return ($s, $w, \@ev);
}

sub replayed {  # the words the events give when replayed in order: { word, text, start_ms, end_ms, status }
    my ($events) = @_;
    my @words;
    for my $e (@$events) {
        if ($e->{kind} eq 'removed') {
            @words = grep { $_->{word} != $e->{word} } @words;
            next;
        }
        my $rec = { map { $_ => $e->{$_} } qw(word text start_ms end_ms status) };
        if (defined $e->{replaces}) {
            my ($at) = grep { $words[$_]{word} == $e->{replaces} } 0 .. $#words;
            die "a replacement names no word\n" unless defined $at;
            splice @words, $at, 1, $rec;
        } else {
            my $at = 0;
            if (defined $e->{after}) {
                my ($p) = grep { $words[$_]{word} == $e->{after} } 0 .. $#words;
                die "an insertion names no word\n" unless defined $p;
                $at = $p + 1;
            }
            splice @words, $at, 0, $rec;
        }
    }
    return @words;
}

for my $window (0, 400) {
    my ($ws, $words, $ev) = words_fed($m, $la, $pcm, $window);
    my @now = replayed($ev);
    ok(scalar(@now) > 0, "the word events (window $window) give words") or diag scalar(@$ev);
    is(join(' ', map { $_->{text} } @now), $ws->text, "replayed in order, the words are the committed text (window $window)");
    is(scalar(grep { $_->{status} ne 'final' } @now), 0, "and every word is final once the stream has ended (window $window)");
    my @starts = map { $_->{start_ms} } @now;
    my @sorted = sort { $a <=> $b } @starts;
    is_deeply(\@starts, \@sorted, "the word starts do not go back (window $window)");
    my %seen;
    is(scalar(grep { $seen{ $_->{word} }++ } @now), 0, "the word ids are not repeated (window $window)");
    is_deeply([ map { $_->{word} } @now ], [ map { $_->{word} } $words->list ], "and the replayed words are the object's words (window $window)");
}

# the language (PLAN.md item 22, the 40-locale successor): a model with language prompts takes its locales, its default is auto, and
# a stream in en-US transcribes the clip; a locale it does not take is refused. A model without prompts takes no language.
my @langs = $m->languages;
if (@langs) {
    is($m->default_language, 'auto', 'the model\'s default language is auto');
    ok((grep { $_ eq 'en-US' } @langs), 'the model takes en-US') or diag "@langs";
    is($m->stream($la)->language, 'auto', 'a stream with no language is in the default');
    my $en = $m->stream($la, language => 'en-US');
    is($en->language, 'en-US', 'a stream in en-US says so');
    die "an en-US push did not start\n" unless $en->start($pcm, final => 1) == 1;
    sleep 0.001 while $en->job == 0;
    $en->take;
    ok(length $en->text, 'the en-US stream transcribes the clip') or diag $en->text;
    ok(!eval { $m->stream($la, language => 'xx-YY'); 1 }, 'a locale the model does not take is refused');
    like($@, qr/no language 'xx-YY'/, 'and says so');
} else {
    is($m->default_prompt, undef, 'a model without language prompts has no default language');
    is($m->stream($la)->language, undef, 'and its streams have none');
    ok(!eval { $m->stream($la, language => 'en-US'); 1 }, 'a model without language prompts refuses a language');
}

done_testing;

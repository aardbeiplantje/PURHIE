use strict;
use warnings;
use Test::More;

use ROCm::Inference::Share;

# ROCm::Inference::Share: the device shared by time. Simulated steps of fixed costs: each round the record picked steps
# and its time is charged. A small model (5 ms a step) beside a large one (200 ms) takes about half the time, so about
# 40 of its steps go in each of the large one's; one that gets work late starts at the others' time; three share in
# thirds. And the prefill chunk while shared.

# run the records for $ms of simulated time; returns { id => [steps, ms] }
sub run_for {
    my ($s, $ms, @who) = @_;
    my %got;
    my $t = 0;
    while ($t < $ms) {
        my $r = $s->pick(@who) or last;
        $s->charge($r, $r->{cost});
        $t += $r->{cost};
        $got{ $r->{id} }[0]++;
        $got{ $r->{id} }[1] += $r->{cost};
    }
    return \%got;
}

{
    my $s = ROCm::Inference::Share->new;
    is($s->pick(), undef, 'nobody with work: none');
    my $a = { id => 'a', cost => 5 };
    is($s->pick($a), $a, 'one with work: it');
}

{
    my $s = ROCm::Inference::Share->new;
    my ($small, $large) = ({ id => 'small', cost => 5 }, { id => 'large', cost => 200 });
    my $got = run_for($s, 20_000, $small, $large);
    my $f = $got->{small}[1] / ($got->{small}[1] + $got->{large}[1]);
    ok($f > 0.45 && $f < 0.55, sprintf('a small and a large model: the small one has %.0f%% of the time', 100 * $f));
    my $per = $got->{small}[0] / $got->{large}[0];
    ok($per > 35 && $per < 45, sprintf('so %.0f of its steps go in each of the large one\'s', $per));
}

{
    my $s = ROCm::Inference::Share->new;
    my ($a, $b) = ({ id => 'a', cost => 10 }, { id => 'b', cost => 10 });
    run_for($s, 5000, $a);  # a alone for 5 s
    my $got = run_for($s, 2000, $a, $b);
    ok(abs($got->{a}[1] - $got->{b}[1]) <= 20, "one that gets work late does not take the device for the time it was idle"
        . " (a $got->{a}[1] ms, b $got->{b}[1] ms)");
    run_for($s, 3000, $a);  # b idle again for 3 s, then back
    $got = run_for($s, 1000, $a, $b);
    ok(abs($got->{a}[1] - $got->{b}[1]) <= 20, "and again after an idle while (a $got->{a}[1] ms, b $got->{b}[1] ms)");
}

{
    my $s = ROCm::Inference::Share->new;
    my @who = map { { id => $_->[0], cost => $_->[1] } } [ 'x', 4 ], [ 'y', 30 ], [ 'z', 150 ];
    my $got = run_for($s, 30_000, @who);
    my $all = 0;
    $all += $_->[1] for values %$got;
    for my $id (qw(x y z)) {
        my $f = $got->{$id}[1] / $all;
        ok($f > 0.28 && $f < 0.39, sprintf('three models: %s has %.0f%% of the time', $id, 100 * $f));
    }
}

# the prefill chunk while shared (target 100 ms)
{
    my $s = ROCm::Inference::Share->new(target_ms => 100);
    my $r = {};
    is($s->chunk($r, 256), 64, 'before its time per token is known: 64 at most');
    is($s->chunk($r, 32), 32, '...or its base');
    $s->charge($r, 50, 10, 64);  # (10 of a 64-token chunk: a short piece, not learned)
    ok(!defined $r->{pf_ms_tok}, 'a step that filled less than half its chunk teaches nothing');
    $s->charge($r, 173, 64, 64);  # 2.7 ms a token: a 27B
    is($s->chunk($r, 256), 32, 'a 27B (2.7 ms a token): 32 (86 ms a step)');
    my $q = {};
    $s->charge($q, 64, 128, 128);  # 0.5 ms a token
    is($s->chunk($q, 256), 128, '0.5 ms a token: 128 (64 ms a step)');
    my $f = {};
    $s->charge($f, 13, 128, 128);  # 0.1 ms a token: a 0.6B
    is($s->chunk($f, 256), 256, '0.1 ms a token: the whole base');
    my $slow = {};
    $s->charge($slow, 1280, 128, 128);  # 10 ms a token
    is($s->chunk($slow, 256), 32, 'not below 32 however slow');
    is($s->chunk($slow, 16), 16, 'nor above a base below it');
    $s->charge($r, 64, 64, 64);  # 1 ms a token now: the average moves (0.7 old + 0.3 new)
    cmp_ok(abs($r->{pf_ms_tok} - (0.7 * 173 / 64 + 0.3 * 1)), '<', 1e-9, 'the time per token is a moving average');
}

# shared: more than one with work, or within the grace seconds after
{
    my $s = ROCm::Inference::Share->new(grace => 2);
    is($s->shared(1, 100), 0, 'one with work, none before: not shared');
    is($s->shared(2, 101), 1, 'two: shared');
    is($s->shared(1, 102.5), 1, 'one, 1.5 s after two: still shared (its next request may be coming)');
    is($s->shared(0, 102.9), 1, '...or none');
    is($s->shared(1, 103.1), 0, 'one, 2.1 s after: not shared');
    is($s->shared(3, 200), 1, 'three: shared');
}

done_testing;

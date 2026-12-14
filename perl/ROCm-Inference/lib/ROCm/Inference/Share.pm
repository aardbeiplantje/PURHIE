package ROCm::Inference::Share;

use strict;
use warnings;
use Time::HiRes ();

our $VERSION = '0.01';

# The device shared by time among the ones that have work on it (the server's chat models, its image run): each round
# the one that has had the least of it steps. A step's time is charged to its record ({vt}: its virtual time, in ms).
# One that has just got work starts at the time of the others (the clock), so a model left idle for a while does not
# take the device for as long as it was idle. While the device is shared, a model's prompt is prefilled in chunks whose
# step takes about target_ms (from its measured time per prompt token), so the others wait no longer than that; and for
# grace seconds after, so one whose next request comes right after its last (an agent's next turn) does not wait a
# whole long step.

sub new {
    my ($class, %o) = @_;
    return bless { target_ms => $o{target_ms} // 200, min_chunk => $o{min_chunk} // 32, grace => $o{grace} // 2,
                   clock => 0, active => {} }, $class;
}

sub target_ms { $_[0]{target_ms} }

# The one of @who (records, each with work now) to step this round; undef for none
sub pick {
    my ($s, @who) = @_;
    my %now;
    for my $r (@who) {
        my $k = 0 + $r;
        $now{$k} = 1;
        $r->{vt} = $s->{clock} if !defined $r->{vt} || !$s->{active}{$k} && $r->{vt} < $s->{clock};  # (just got work)
    }
    $s->{active} = \%now;
    return undef unless @who;
    my ($p) = sort { $a->{vt} <=> $b->{vt} } @who;
    $s->{clock} = $p->{vt};
    return $p;
}

# Whether the device counts as shared this round, with $n that have work now (at $now, seconds; the time of day by
# default): more than one now, or within grace seconds of a round that had more than one
sub shared {
    my ($s, $n, $now) = @_;
    $now //= Time::HiRes::time();
    $s->{multi_at} = $now if $n > 1;
    return defined $s->{multi_at} && $now - $s->{multi_at} < $s->{grace} ? 1 : 0;
}

# r's step took $ms; it prefilled $tokens of a prompt in chunks of $chunk (the time per token is learned from a step
# that filled at least half its chunk: a short last piece costs about as much as a whole one)
sub charge {
    my ($s, $r, $ms, $tokens, $chunk) = @_;
    $r->{vt} = ($r->{vt} // $s->{clock}) + $ms;
    if ($tokens && $chunk && $tokens >= $chunk / 2) {
        my $per = $ms / $tokens;
        $r->{pf_ms_tok} = defined $r->{pf_ms_tok} ? 0.7 * $r->{pf_ms_tok} + 0.3 * $per : $per;
    }
    return;
}

# The prefill chunk for r while the device is shared: $base halved until a step would take at most target_ms, not below
# min_chunk (64 at most before r's time per token is known)
sub chunk {
    my ($s, $r, $base) = @_;
    my $per = $r->{pf_ms_tok};
    return $base < 64 ? $base : 64 unless defined $per;
    my $c = $base;
    $c = int($c / 2) while $c / 2 >= $s->{min_chunk} && $c * $per > $s->{target_ms};
    return $c;
}

1;

__END__

=head1 NAME

ROCm::Inference::Share - the device shared by time among the models that have work

=head1 SYNOPSIS

    my $share = ROCm::Inference::Share->new(target_ms => 200);
    # each round, of the records with work now:
    if (my $r = $share->pick(@busy)) {
        my $chunk = $share->shared(scalar @busy) ? $share->chunk($r, 256) : 256;
        my $t0 = Time::HiRes::time();
        ... one step of $r, its prompts prefilled in chunks of $chunk ...
        $share->charge($r, 1000 * (Time::HiRes::time() - $t0), $prompt_tokens_done, $chunk);
    }

=head1 DESCRIPTION

C<pick> returns the record that has had the least of the device's time (its C<vt>, in milliseconds); one that was
not among the last call's starts at the time of the others. C<charge> adds a step's time, and learns the record's
time per prompt token (C<pf_ms_tok>) from a step that prefilled at least half its chunk. C<chunk> is the prefill
chunk while the device is shared: the base halved until a step would take at most C<target_ms>, not below
C<min_chunk> (32); 64 at most before the time per token is known. C<shared> says whether the device counts as
shared: more than one record has work, or did within C<grace> seconds (2). The records are the caller's hashes: C<vt> and
C<pf_ms_tok> are kept in them.

=cut

package ROCm::Inference::Expand;

# The prompt expansion of MiniMax-H3-Image, as its release does it: a chat model rewrites a short prompt into one detailed
# caption and picks the aspect ratio of the image, from the release's system prompt and task template. Those texts belong to the
# release (the PE repository's prompt/t2i), so the server reads them from the directory given by --expander-prompts; none is
# copied into this repository. The chat model answers one JSON object with the two keys expanded_caption and aspect_ratio.

use strict;
use warnings;
use JSON::PP ();
use Exporter 'import';

our @EXPORT_OK = qw(load_prompts render_messages parse_answer ratio_size ALLOWED_RATIOS);

# the aspect ratios the release's task template allows
my @RATIOS = qw(1:1 5:4 4:3 3:2 16:9 21:9 4:5 3:4 2:3 9:16);
sub ALLOWED_RATIOS { @RATIOS }

# load_prompts($dir): { system, task } read from DIR/system_prompt.txt and DIR/task_prompt.txt. The task has one {} for the
# prompt; its {{ and }} are single braces (the JSON example), as in Python's str.format.
sub load_prompts {
    my ($dir) = @_;
    my %text;
    for my $name (qw(system_prompt.txt task_prompt.txt)) {
        my $path = "$dir/$name";
        open my $fh, '<:encoding(UTF-8)', $path or die "$path: $!\n";
        $text{$name} = do { local $/; <$fh> };
        close $fh;
    }
    my $system = $text{'system_prompt.txt'};
    $system =~ s/\s+\z//;
    my $task = $text{'task_prompt.txt'};
    die "$dir/task_prompt.txt: no {} for the prompt\n" unless $task =~ /\{\}/;
    return { system => $system, task => $task };
}

# render_messages($prompts, $prompt): the chat messages, the system prompt and then the task with the prompt in its place
sub render_messages {
    my ($P, $prompt) = @_;
    my ($head, $tail) = split /\{\}/, $P->{task}, 2;
    my $unescape = sub { my $s = shift; $s =~ s/\{\{/{/g; $s =~ s/\}\}/}/g; return $s };
    return [
        { role => 'system', content => $P->{system} },
        { role => 'user', content => $unescape->($head) . $prompt . $unescape->($tail) },
    ];
}

# parse_answer($text): (caption and ratio) of the chat model's answer, or (undef, why) when it is not the one JSON object
# the release asks for
sub parse_answer {
    my ($text) = @_;
    my $j = eval { JSON::PP->new->decode($text // '') };
    return (undef, 'the answer is not JSON') unless ref $j eq 'HASH';
    my $keys = join ',', sort keys %$j;
    return (undef, "the answer has the keys $keys") unless $keys eq 'aspect_ratio,expanded_caption';
    my ($caption, $ratio) = @$j{qw(expanded_caption aspect_ratio)};
    return (undef, 'the caption is empty') unless defined $caption && !ref $caption && $caption =~ /\S/;
    return (undef, "the ratio '" . ($ratio // '') . "' is not one of the allowed ones")
        unless defined $ratio && !ref $ratio && grep { $_ eq $ratio } @RATIOS;
    $caption =~ s/\A\s+|\s+\z//g;
    return ({ caption => $caption, ratio => $ratio }, undef);
}

# ratio_size($ratio, $area): WIDTHxHEIGHT of about $area pixels (default one megapixel) at the ratio, both sides multiples of 32.
# The release's sizes are about 16 megapixels; the canvas of the pipeline scales a request up to 2048 x 2048 either way.
sub ratio_size {
    my ($ratio, $area) = @_;
    $area //= 1024 * 1024;
    my ($x, $y) = split /:/, $ratio;
    my $side = sub { my $n = int($_[0] / 32 + 0.5) * 32; $n < 32 ? 32 : $n };
    return $side->(sqrt($area * $x / $y)) . 'x' . $side->(sqrt($area * $y / $x));
}

1;

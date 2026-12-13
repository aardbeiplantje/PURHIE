use strict;
use warnings;
use Test::More;

use Fcntl qw(O_WRONLY O_CREAT O_EXCL);
use ROCm::Inference qw(:all);

# A model's scratch regions are private to its process: an anonymous file each (O_TMPFILE in /dev/shm), not the fixed names the
# engine used to open with O_TRUNC (/dev/shm/qwen_scratch.bin and the rest). Two processes loading a model at the same moment could
# both map such a file: one's activations in the other's, garbage text in both (seen once in a parallel run of t/80 and t/81). A file
# planted at each old name stands for another process's region: a load and a generation leave it as it was, and the process maps
# none of those names.
# Needs a GPU and a model: ROCM_INFERENCE_TEST_MODEL=<gguf>
my $path = $ENV{ROCM_INFERENCE_TEST_MODEL};
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL to a GGUF model to run' unless $path && -f $path;
plan skip_all => 'no /dev/shm' unless -d '/dev/shm' && -w '/dev/shm';

my @names = map { "/dev/shm/$_.bin" } qw(qwen_scratch qwen_recurrent_state qwen_recurrent_ckpt qwen_seq_logits qwen_seqs_logits
                                         qwen_gemma_router qwen_hc_up_pad glm5_state glm5_state_rows);
my $mark = ("another process's region\n" x 200);
my @planted;
for my $n (@names) {
    sysopen(my $fh, $n, O_WRONLY | O_CREAT | O_EXCL, 0600) or next;  # (a file already there is not ours: left alone)
    print {$fh} $mark;
    close $fh;
    push @planted, $n;
}
END { unlink @planted if @planted }
ok(@planted, scalar(@planted) . ' of ' . scalar(@names) . ' old names planted') or BAIL_OUT('no name could be planted');

my $m = load_model($path);
kv_cache_init($m, 2048);
my ($ids) = generate($m, tokenize($m, 'The capital of France is'), { max_new_tokens => 8, temperature => 0, ignore_eog => 1 });
is(scalar @$ids, 8, 'the model loads and generates');

for my $n (@planted) {
    my $now = -e $n ? do { open my $fh, '<', $n or die "$n: $!"; local $/; <$fh> } : undef;
    ok(defined $now && $now eq $mark, "$n is left as it was") or diag defined $now ? length($now) . ' bytes now' : 'it is gone';
}
my $maps = do { open my $fh, '<', "/proc/$$/maps" or die "maps: $!"; local $/; <$fh> };
my @mapped = grep { my $b = $_ =~ s{\A/dev/shm/}{}r; $maps =~ /\Q$b\E/ } @names;
is("@mapped", '', 'none of the old names is mapped');
like($maps, qr{/dev/shm/#\d+ \(deleted\)}, 'the regions are anonymous files in /dev/shm');
done_testing;

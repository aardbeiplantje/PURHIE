package ROCm::Inference;

use strict;
use warnings;

use Carp qw(croak);
use Digest::SHA qw(sha256);
use POSIX ();
use Exporter 'import';

our $VERSION;

BEGIN {  # at compile time: the constants below call into the XS
    $VERSION = '0.01';
    require XSLoader;
    XSLoader::load('ROCm::Inference', $VERSION);
}

# The C library (libinference.so) mapped one function per C call; plus the plain-Perl chat helpers below
our @EXPORT_OK = qw(
    health_start health_stop health_activity health_now health_history health_crashes
    model_info quantize quant_row_size quant_can_encode load_model load_begin prefetch_begin free_model kv_cache_init set_lm_head_q8 set_draft_model set_draft_tokens set_prefill_batch set_event_handler
    set_swa_ring swa_ring stage_info set_kv_type
    seq_new seq_select seq_current seq_free stream_begin chat_start step_streams step_chats
    embedding_dim embed hidden_size
    tokenize detokenize chat_template bos_id eos_id token_is_eog vocab_size
    n_ctx n_past reset prefill decode_token get_logits
    generate last_prompt_stats last_error
    store_open store_close store_set_lazy store_stats store_block_names
    chat_render chat reply_tags thinking_levels
    vision_load image_prompt set_mm set_mm_rows prompt_reuse prompt_keys mm_rope_delta whisper_load nemotron_load speech_load speech_wav16 speech_flac16 speech_voice speech_voice_write
    speech_wav_samples sd_load
    STOP_NONE STOP_EOG STOP_MAX_TOKENS STOP_STRING STOP_CALLBACK STOP_CONTEXT_FULL STOP_REPEAT
    merge_sampling
);
our %EXPORT_TAGS = (all => \@EXPORT_OK);

use constant {
    STOP_NONE         => _constant_stop(0),
    STOP_EOG          => _constant_stop(1),
    STOP_MAX_TOKENS   => _constant_stop(2),
    STOP_STRING       => _constant_stop(3),
    STOP_CALLBACK     => _constant_stop(4),
    STOP_CONTEXT_FULL => _constant_stop(5),
};
# a reply stopped by the loop guard (LoopGuard): not one the C side reports (its stop reasons end at 5)
use constant STOP_REPEAT => 6;

# model_info($path): what a GGUF is, from its header (the XS _model_info_raw). The model's own sampling defaults
# (general.sampling.*) come as the floats they were stored as (0.949999988 for 0.95): rounded to six significant
# digits here
sub model_info {
    my $info = _model_info_raw(@_);
    my $s = $info->{sampling} or return $info;
    $s->{$_} = 0 + sprintf('%.6g', $s->{$_}) for grep { exists $s->{$_} } qw(temperature top_p min_p);
    return $info;
}

# merge_sampling(\%request, \%model_sampling, \@fallback): the request's sampling options (temperature, top_k, top_p,
# min_p) against the model's own (model_info's sampling). Per key: the request's value wins; a key the request does
# not give takes the model's value when it has one. A key named in @fallback is the request's value only as a
# fallback: the model's value wins when it has one. Changes %request in place and returns it
sub merge_sampling {
    my ($req, $model, $fallback) = @_;
    my %fb = map { $_ => 1 } @{ $fallback // [] };
    for my $k (qw(temperature top_k top_p min_p)) {
        my $has_req = defined $req->{$k};
        my $has_model = ref $model eq 'HASH' && defined $model->{$k};
        if ($fb{$k}) {
            $req->{$k} = $model->{$k} if $has_model;
        } elsif (!$has_req && $has_model) {
            $req->{$k} = $model->{$k};
        }
    }
    return $req;
}

# Python methods that chat templates call on strings and dicts (content.startswith('<tool_response>'),
# content.split('</think>')[-1].lstrip('\n'), tool.get('name'), ...). Minijinja's C API has no pycompat layer,
# so _py_methods rewrites RECV.name(args) inside template tags to (RECV|py_name(args)), and these filters give
# the Python semantics; a name mapped to a string uses that builtin filter instead.
sub _py_strip_re { defined $_[0] ? '[' . quotemeta($_[0]) . ']' : '\s' }
sub _py_bool { require JSON::PP; $_[0] ? JSON::PP::true() : JSON::PP::false() }
our %PY_METHODS = (
    startswith => sub {
        my ($s, $p) = (shift // '', shift);
        _py_bool(grep { index($s, $_) == 0 } ref $p eq 'ARRAY' ? @$p : ($p // ''));
    },
    endswith => sub {
        my ($s, $p) = (shift // '', shift);
        _py_bool(grep { length($s) >= length && substr($s, length($s) - length) eq $_ } ref $p eq 'ARRAY' ? @$p : ($p // ''));
    },
    split => sub {
        my ($s, $sep, $max) = (shift // '', @_);
        my $limit = defined $max && $max >= 0 ? $max + 1 : -1;
        return [ split /\Q$sep\E/, $s, $limit ] if defined $sep;
        $s =~ s/^\s+//;
        [ split /\s+/, $s, $limit < 0 ? 0 : $limit ];
    },
    strip  => sub { my ($s, $re) = (shift // '', _py_strip_re(shift)); $s =~ s/^$re+//; $s =~ s/$re+\z//; $s },
    lstrip => sub { my ($s, $re) = (shift // '', _py_strip_re(shift)); $s =~ s/^$re+//; $s },
    rstrip => sub { my ($s, $re) = (shift // '', _py_strip_re(shift)); $s =~ s/$re+\z//; $s },
    upper  => sub { uc(shift // '') },
    lower  => sub { lc(shift // '') },
    replace => sub {
        my ($s, $old, $new, $n) = (shift // '', shift // '', shift // '', shift);
        return $s if $old eq '';
        my $out = '';
        while ((!defined $n || $n-- > 0) && (my $i = index($s, $old)) >= 0) {
            $out .= substr($s, 0, $i) . $new;
            $s = substr($s, $i + length $old);
        }
        $out . $s;
    },
    get => sub {
        my ($h, $k, $def) = @_;
        ref $h eq 'HASH' && defined $k && defined $h->{$k} ? _py_out($h->{$k}) : $def;
    },
    items => \&_py_items,
);

# Key order. Perl hashes have no order, so json_ordered reads JSON with each object's keys in the text's order: the
# object gets the list of them under ORDER_KEY ("\x01order"). _py_tojson and the items filter write an object's keys in
# that order, as Python's json.dumps and dict.items() do for a client's JSON, so a tool definition and a tool call's
# arguments render as the client wrote them. An object without the list (built in Perl) has its keys sorted.
our $ORDER_KEY = "\x01order";
my $JS_ONE;  # JSON::PP for one string or number, as it writes them (created when first used)
sub _js_one { require JSON::PP; $JS_ONE //= JSON::PP->new->allow_nonref }

sub _py_keys {
    my ($h) = @_;
    my $o = $h->{$ORDER_KEY};
    my %seen;
    grep { $_ ne $ORDER_KEY && exists $h->{$_} && !$seen{$_}++ } (ref $o eq 'ARRAY' ? @$o : ()), sort keys %$h;
}

# json.dumps(v, ensure_ascii=False): ", " and ": " separators, non-ASCII kept, keys in order (see _py_keys)
sub _py_dumps {
    my ($v) = @_;
    return 'null' unless defined $v;
    return '{' . join(', ', map { _js_one()->encode($_) . ': ' . _py_dumps($v->{$_}) } _py_keys($v)) . '}'
        if ref $v eq 'HASH';
    return '[' . join(', ', map { _py_dumps($_) } @$v) . ']' if ref $v eq 'ARRAY';
    return $v ? 'true' : 'false' if ref $v eq 'JSON::PP::Boolean';
    _js_one()->encode($v);
}

# The tojson filter (tool call arguments, tool definitions); indented output (tojson with an indent) keeps sorted keys
sub _py_tojson {
    my ($v, $indent) = @_;
    if ($indent) {
        require JSON::PP;
        my $js = JSON::PP->new->canonical->allow_nonref->allow_blessed;
        return $js->indent->indent_length($indent)->space_after->encode($v) =~ s/\n\z//r;
    }
    _py_dumps($v);
}

# A value as a filter returns it to Minijinja, at any depth. Minijinja hands a filter its booleans as core booleans, and
# minijinja-xs turns a returned core boolean into the number 1 or 0; a blessed JSON::PP::Boolean comes back as a bool.
my $is_core_bool;  # builtin::is_bool (Perl 5.36 and later); an older perl has no core booleans to convert
{ no warnings 'experimental::builtin'; $is_core_bool = defined &builtin::is_bool ? \&builtin::is_bool : sub { 0 } }
sub _py_out {
    no warnings 'experimental::builtin';  # the builtin warns in the caller's scope, here
    my ($v) = @_;
    return ($v ? _py_bool(1) : _py_bool(0)) if $is_core_bool->($v);
    return [ map { _py_out($_) } @$v ] if ref $v eq 'ARRAY';
    return { map { $_ => _py_out($v->{$_}) } keys %$v } if ref $v eq 'HASH';
    $v;
}

# The items filter: [key, value] pairs in the object's key order (the values as _py_out returns them)
sub _py_items {
    my ($h) = @_;
    ref $h eq 'HASH' ? [ map { [ $_, _py_out($h->{$_}) ] } _py_keys($h) ] : [];
}

# json_ordered($text): the JSON text as JSON::PP reads it, except that every object also carries its keys in the text's
# order (under ORDER_KEY). A duplicate key keeps its first place and its last value, as Python's json.loads does. Dies on
# malformed text.
sub json_ordered {
    my ($text) = @_;
    croak 'json_ordered: no text' unless defined $text;
    my $s = $text;
    pos($s) = 0;
    my $v = _jo_value(\$s);
    _jo_ws(\$s);
    _jo_fail(\$s, 'the end of the text') unless (pos($s) // 0) == length $s;
    return $v;
}

sub _jo_ws { ${ $_[0] } =~ /\G[ \t\r\n]*/gc; return }

sub _jo_fail {
    my ($r, $what) = @_;
    croak sprintf('json_ordered: %s expected at character %d', $what, pos($$r) // 0);
}

sub _jo_value {
    my ($r) = @_;
    _jo_ws($r);
    if ($$r =~ /\G\{/gc) {
        my (%h, @order);
        _jo_ws($r);
        unless ($$r =~ /\G\}/gc) {
            while (1) {
                _jo_ws($r);
                $$r =~ /\G("[^"\\]*(?:\\.[^"\\]*)*")/gcs or _jo_fail($r, 'a key');
                my $key = _js_one()->decode(my $raw = $1);
                _jo_ws($r);
                $$r =~ /\G:/gc or _jo_fail($r, "':'");
                my $val = _jo_value($r);
                push @order, $key unless exists $h{$key};
                $h{$key} = $val;
                _jo_ws($r);
                last if $$r =~ /\G\}/gc;
                $$r =~ /\G,/gc or _jo_fail($r, "',' or '}'");
            }
        }
        $h{$ORDER_KEY} = \@order;
        return \%h;
    }
    if ($$r =~ /\G\[/gc) {
        my @a;
        _jo_ws($r);
        unless ($$r =~ /\G\]/gc) {
            while (1) {
                push @a, _jo_value($r);
                _jo_ws($r);
                last if $$r =~ /\G\]/gc;
                $$r =~ /\G,/gc or _jo_fail($r, "',' or ']'");
            }
        }
        return \@a;
    }
    # a string with nothing to unescape is itself (JSON::PP goes through it a character at a time: 1.6 s for a 2 MB picture)
    if ($$r =~ /\G"([^"\\\x00-\x1f]*)"/gc) { return my $plain = $1 }
    if ($$r =~ /\G("[^"\\]*(?:\\.[^"\\]*)*")/gcs) { return _js_one()->decode(my $raw = $1) }
    if ($$r =~ /\G(-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)/gc) { return 0 + (my $n = $1) }
    if ($$r =~ /\Gtrue/gc) { require JSON::PP; return JSON::PP::true() }
    if ($$r =~ /\Gfalse/gc) { require JSON::PP; return JSON::PP::false() }
    return undef if $$r =~ /\Gnull/gc;
    _jo_fail($r, 'a value');
}

# A run of tool messages follows the calls it answers, as the Qwen4 encoder renders it (its reorder_tool_results): each
# run of consecutive tool messages is put in the order of its calls, matched by tool_call_id to the preceding assistant
# message's tool_calls[].id. A run with an unmatched id is left as it is.
sub _reorder_tool_results {
    my ($messages) = @_;
    my (@out, %index);
    my $i = 0;
    while ($i < @$messages) {
        my $m = $messages->[$i];
        my $role = ref $m eq 'HASH' ? ($m->{role} // '') : '';
        if ($role eq 'assistant') {
            %index = ();
            my $pos = 0;
            for my $c (ref $m->{tool_calls} eq 'ARRAY' ? @{ $m->{tool_calls} } : ()) {
                $pos++;
                next unless ref $c eq 'HASH' && defined $c->{id};
                $index{ $c->{id} } //= $pos;
            }
            push @out, $m;
            $i++;
            next;
        }
        if ($role ne 'tool') { push @out, $m; $i++; next }
        my (@run, $unmatched);
        my $off = 0;
        while ($i < @$messages && ref $messages->[$i] eq 'HASH' && ($messages->[$i]{role} // '') eq 'tool') {
            my $tm = $messages->[$i];
            my $cid = exists $tm->{tool_call_id} ? $tm->{tool_call_id} : $tm->{id};
            my $pos = defined $cid ? $index{$cid} : undef;
            $unmatched = 1 unless defined $pos;
            push @run, [ $pos, $off++, $tm ];
            $i++;
        }
        my @sorted = $unmatched ? @run : sort { $a->[0] <=> $b->[0] || $a->[1] <=> $b->[1] } @run;
        push @out, map { $_->[2] } @sorted;
    }
    return \@out;
}

# The method calls in a template's {{ }} and {% %} tags as filter calls (see %PY_METHODS)
sub _py_methods {
    my ($tmpl) = @_;
    my $names = join '|', keys %PY_METHODS;
    my $tag = sub {
        my ($s) = @_;
        while (1) {
            my @t = $s =~ /\G('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|\w+|\s+|.)/gs;
            my ($j) = grep { $t[$_] eq '.' && ($t[$_ + 1] // '') =~ /^(?:$names)\z/ && ($t[$_ + 2] // '') eq '(' } 0 .. $#t;
            # the Jinja spelling of .items() (x|items) is the same filter: a builtin items would list an object's order key
            return $s =~ s{\|(\s*)items(?!\w)}{|$1py_items}gr unless defined $j;
            # the receiver: names, attributes, subscripts, calls and string literals left of the dot
            my $k = $j;
            while ($k > 0) {
                my $p = $t[$k - 1];
                if ($p eq ')' || $p eq ']') {
                    my ($close, $open, $d) = ($p, $p eq ')' ? '(' : '[', 0);
                    do { --$k; $d += ($t[$k] eq $close) - ($t[$k] eq $open) } while ($d && $k > 0);
                } elsif ($p =~ /^(?:\w+|\.|['"].*)\z/s) {
                    --$k;
                } else {
                    last;
                }
            }
            my ($e, $d) = ($j + 2, 0);  # the closing parenthesis of the call
            for (; $e <= $#t; ++$e) { $d += ($t[$e] eq '(') - ($t[$e] eq ')'); last unless $d }
            my $f = $PY_METHODS{ $t[$j + 1] };
            $s = join '', @t[0 .. $k - 1], '(', @t[$k .. $j - 1], '|', ref $f ? "py_$t[$j + 1]" : $f,
                @t[$j + 2 .. $e], ')', @t[$e + 1 .. $#t];
        }
    };
    $tmpl =~ s/(\{\{|\{%)(.*?)(\}\}|%\})/$1 . $tag->($2) . $3/gse;
    return $tmpl;
}

# Minijinja 0.1.1: callbacks that die abort the rendering, blessed (boolean) returns, Perl character strings
our $MINIJINJA_VERSION = '0.1.1';
sub _require_minijinja { eval { require Minijinja; Minijinja->VERSION($MINIJINJA_VERSION); 1 } }

# chat_render($model, \@messages, %vars): the conversation as prompt text, rendered with the model's own chat
# template (the GGUF's tokenizer.chat_template) by Minijinja. Template variables: messages, bos_token,
# eos_token, add_generation_prompt (default 1), and any %vars (e.g. enable_thinking => 0, tools => [...]);
# template_name => 'name' picks tokenizer.chat_template.<name>, template => $text renders with $text instead. When tokenize adds a BOS (Gemma), the text
# goes without the template's leading one, so that tokenize($m, $text) has it once.
sub chat_render {
    my ($m, $messages, %vars) = @_;
    _require_minijinja() or croak "ROCm::Inference::chat_render needs the Minijinja module $MINIJINJA_VERSION: $@";
    my $name = delete $vars{template_name};
    my $own = delete $vars{template};  # (a template of the caller's instead of the model's)
    my $tmpl = defined $own ? $own : defined $name ? chat_template($m, $name) : chat_template($m);
    croak "ROCm::Inference::chat_render: the model has no chat template" . ($name ? " '$name'" : '')
        unless defined $tmpl;
    my ($bos, $eos) = (bos_id($m), eos_id($m));
    my %ctx = (
        messages              => $messages,
        add_generation_prompt => 1,
        bos_token             => $bos >= 0 ? detokenize($m, [$bos]) : '',
        eos_token             => $eos >= 0 ? detokenize($m, [$eos]) : '',
        %vars,
    );
    my $text = _render_template($tmpl, \%ctx);
    # tokenize adds the BOS itself when the model wants one (Gemma): drop the template's, as llama.cpp does
    my $add = tokenize($m, '');
    substr($text, 0, length $ctx{bos_token}, '')
        if length $ctx{bos_token} && @$add && $add->[0] == $bos && index($text, $ctx{bos_token}) == 0;
    return $text;
}

# The thinking levels a request can ask for (reasoning_effort), from the least to the most
our @THINKING_LEVELS = qw(low medium high xhigh max);

# The thinking levels a chat template knows, as its reasoning_effort variable: $render->($level) renders a short chat
# with that level (undef: with none) and returns the text, or dies when the template refuses the level
# (raise_exception). The template's levels are those it renders. When each renders as no level does, the template does
# not read reasoning_effort (Qwen3, Qwen3.5/3.6, Gemma 4: thinking is on or off) and the answer is undef. Else it is
# {level => the template's level} for each of @THINKING_LEVELS: a level the template lacks is the nearest one it has,
# the higher one of two as near. Qwen4's levels are xhigh, high and low, so medium is high; Qwen3.8's are xhigh, medium
# and low, so high is xhigh.
sub thinking_levels {
    my ($render) = @_;
    my $plain = eval { $render->(undef) };
    return undef unless defined $plain;
    my (@known, $read);
    for my $i (0 .. $#THINKING_LEVELS) {
        my $text = eval { $render->($THINKING_LEVELS[$i]) };
        next unless defined $text;
        push @known, $i;
        $read = 1 if $text ne $plain;
    }
    return undef unless $read;
    my %map;
    for my $i (0 .. $#THINKING_LEVELS) {
        my ($near) = sort { abs($a - $i) <=> abs($b - $i) || $b <=> $a } @known;
        $map{ $THINKING_LEVELS[$i] } = $THINKING_LEVELS[$near];
    }
    return \%map;
}

# The tojson calls of a template with their keyword arguments as the filter takes them: indent=N as the positional
# N (Llama 3's tool definitions: tojson(indent=4)); ensure_ascii=False goes (the filter keeps non-ASCII text as it
# is, which is what ensure_ascii=False asks for: GLM-5.3's tool definitions and arguments). Any other keyword
# argument stays, and Minijinja refuses it.
sub _tojson_args {
    my ($src) = @_;
    $src =~ s/\btojson\(([^()]*)\)/_tojson_call($1)/ge;
    return $src;
}
sub _tojson_call {
    my ($inner) = @_;
    my ($indent, @rest);
    for my $arg (grep { length } map { s/^\s+|\s+\z//gr } split /,/, $inner) {
        if ($arg =~ /^indent\s*=\s*(\d+)\z/) {
            $indent = $1;
        } elsif ($arg !~ /^ensure_ascii\s*=\s*(?:False|false)\z/) {
            push @rest, $arg;
        }
    }
    my @args = (defined $indent ? $indent : (), @rest);
    return @args ? 'tojson(' . join(', ', @args) . ')' : 'tojson';
}

# A chat template rendered by Minijinja with the Python methods (%PY_METHODS) and tojson
sub _render_template {
    my ($tmpl, $vars) = @_;
    my %ctx = %$vars;
    # a template that asks for it (its reorder_tool_results note) gets its tool results in the order of their calls
    $ctx{messages} = _reorder_tool_results($ctx{messages})
        if index($tmpl, 'reorder_tool_results') >= 0 && ref $ctx{messages} eq 'ARRAY';
    # Perl has no booleans, and templates test these with 'is false' / 'is true'
    require JSON::PP;
    for (grep { exists $ctx{$_} && !ref $ctx{$_} } qw(add_generation_prompt enable_thinking)) {
        $ctx{$_} = $ctx{$_} ? JSON::PP::true() : JSON::PP::false();
    }
    my $env = Minijinja::minijinja();
    # as transformers' apply_chat_template (and llama.cpp) render chat templates: a block tag's newline and the
    # whitespace before it on its line go (Nemotron-3's template depends on it; Qwen's and Gemma's use {%- -%})
    Minijinja::set_trim_blocks($env, 1);
    Minijinja::set_lstrip_blocks($env, 1);
    Minijinja::add_filter($env, "py_$_", $PY_METHODS{$_}) for grep { ref $PY_METHODS{$_} } keys %PY_METHODS;
    Minijinja::add_filter($env, 'tojson', \&_py_tojson);
    Minijinja::add_function($env, 'raise_exception', sub { die(($_[0] // 'template error') . "\n") });
    # Llama 3's "Today Date" (as llama.cpp's renderer provides it)
    Minijinja::add_function($env, 'strftime_now', sub { require POSIX; POSIX::strftime($_[0] // '%Y-%m-%d', localtime) });
    # filters take no keyword arguments here: tojson's are written as the filter takes them (see _tojson_args)
    my $src = _tojson_args(_py_methods($tmpl));
    my $text = Minijinja::render_str($env, 'chat_template', $src, \%ctx);
    croak "ROCm::Inference::chat_render: " . (Minijinja::error_detail() // 'template error') unless defined $text;
    return $text;
}

# The tags that mark a reply's reasoning and its tool calls; everything else is content. reasoning's third
# entry is the text that closes it when max_thinking_tokens runs out. %REPLY_TAGS is the Qwen / Nemotron set
# (the default); %REPLY_TAG_SETS has one set per chat format, and reply_tags($m) picks the model's
our %REPLY_TAGS = (reasoning => ['<think>', '</think>', "\n</think>\n\n"], tool_call => ['<tool_call>', '</tool_call>']);
our %REPLY_TAG_SETS = (
    qwen   => \%REPLY_TAGS,
    # Gemma-4: <|channel>thought\n...<channel|>, <|tool_call>call:name{key:value,...}<tool_call|>
    gemma4 => { reasoning => ['<|channel>thought', '<channel|>', "\n<channel|>"],
                tool_call => ['<|tool_call>', '<tool_call|>'] },
    # Llama 3.x: a tool call is <|python_tag|>{json} (ended by <|eom_id|>, an end-of-generation token) or a reply
    # that is just {"name": ..., "parameters": {...}} (json_calls); no reasoning, but <think> as DeepSeek-R1's
    # Llama distills write it. Picked by the header tags its template writes (detect).
    llama3 => { reasoning => ['<think>', '</think>', "\n</think>\n\n"], tool_call => ['<|python_tag|>', '<|eom_id|>'],
                json_calls => 1, detect => ['<|start_header_id|>', '<|eot_id|>'] },
);
my @REPLY_KINDS = qw(reasoning tool_call);  # the tag pairs of a set (the other keys are options)

# reply_tags($m): the tag set (%REPLY_TAG_SETS) of the model's chat format, from the tags its chat template
# writes; the default %REPLY_TAGS when there is no template or no other set matches
sub reply_tags {
    my ($m) = @_;
    my $tmpl = eval { chat_template($m) } // '';
    for my $name (grep { $_ ne 'qwen' } sort keys %REPLY_TAG_SETS) {
        my $set = $REPLY_TAG_SETS{$name};
        my @need = $set->{detect} ? @{ $set->{detect} } : map { @{ $set->{$_} }[0, 1] } @REPLY_KINDS;
        return $set unless grep { index($tmpl, $_) < 0 } @need;
    }
    return \%REPLY_TAGS;
}

# A splitter for a reply's text as it streams: feed($text) takes the next piece (true when on_delta asked to
# stop), finish() the end. Pieces go to on_delta($text, $kind) by kind: 'reasoning', 'content' or 'tool_call'
# (a tool call block's inner text), without the tags. Reasoning and content are trimmed as the chat templates
# trim them (leading whitespace dropped, trailing whitespace held back until more text follows), so the
# deltas of a kind add up to the message's field. Tags are found in the text, not by token: the text a token
# brings may arrive with the next one. With json_calls (Llama 3), content that starts with { is held back to the
# end: a reply that is a JSON tool call becomes one, anything else is content after all.
sub _reply_splitter {
    my ($kind, $on_delta, $tags) = @_;
    $tags //= \%REPLY_TAGS;
    my (%text, %hold, @calls, $buf, $stop, $json) = (reasoning => '', content => '');
    my $json_calls = $tags->{json_calls};
    $buf = '';
    my $put;
    $put = sub {
        my ($k, $t) = @_;
        if ($k eq 'content' && $json_calls && !length $text{content}) {
            if (defined $json) { $json .= $t; return }
            if ($t =~ /\A\s*\{/) { $json = $t; return }
        }
        if ($k eq 'tool_call') {
            $calls[-1] .= $t;
        } else {
            $t = $hold{$k} . $t if defined $hold{$k};
            $t =~ s/^\s+// unless length $text{$k};
            $t =~ s/(\s*)\z//;
            $hold{$k} = $1;
            $text{$k} .= $t;
        }
        $stop = 1 if length $t && $on_delta && $on_delta->($t, $k);
    };
    my $feed = sub {
        $buf .= $_[0] // '';
        while (length $buf) {
            # the tags that can end this kind: its close tag, or in content the open tags
            my %next = $kind eq 'content' ? map { $tags->{$_}[0] => $_ } @REPLY_KINDS : ($tags->{$kind}[1] => 'content');
            my ($at, $tag) = (-1, undef);
            for my $t (keys %next) {
                my $i = index($buf, $t);
                ($at, $tag) = ($i, $t) if $i >= 0 && ($at < 0 || $i < $at);
            }
            if ($at < 0) {  # keep what could be the start of a tag
                my $keep = 0;
                for my $t (keys %next) {
                    my $n = length($t) - 1;
                    $n = length $buf if $n > length $buf;
                    for (; $n > $keep; --$n) {
                        if (substr($buf, -$n) eq substr($t, 0, $n)) { $keep = $n; last }
                    }
                }
                $put->($kind, substr($buf, 0, length($buf) - $keep, '')) if length($buf) > $keep;
                last;
            }
            $put->($kind, substr($buf, 0, $at)) if $at > 0;
            substr($buf, 0, $at + length $tag, '');
            $kind = $next{$tag};
            push @calls, '' if $kind eq 'tool_call';
        }
        my $s = $stop;
        $stop = 0;
        return $s;
    };
    return {
        feed   => $feed,
        kind   => sub { $kind },
        finish => sub {
            $put->($kind, $buf) if length $buf;
            $buf = '';
            if (defined $json) {  # a held-back reply: a JSON tool call, or content after all
                my $t = $json;
                undef $json;
                $json_calls = 0;
                _parse_tool_call($t) ? push(@calls, $t) : $put->('content', $t);
            }
            my %msg = (role => 'assistant', content => $text{content});
            $msg{reasoning_content} = $text{reasoning} if length $text{reasoning};
            for my $raw (@calls) {
                my $call = _parse_tool_call($raw);
                push @{ $msg{$call ? 'tool_calls' : 'invalid_tool_calls'} }, $call // $raw;
            }
            return \%msg;
        },
    };
}

# A tool call block's text as { type => 'function', function => { name, arguments => {...} } }: Qwen3.5+ XML
# (<function=name> <parameter=p>value</parameter>, values as written), Qwen3 / Llama 3 JSON ({"name", "arguments"
# or "parameters"}) or
# Gemma-4 (call:name{key:value,...}); undef when it is none of those
sub _parse_tool_call {
    my ($t) = @_;
    if ($t =~ /^\s*call:([^{\s]+)\{/gc) {
        my $name = $1;
        pos($t) -= 1;
        my ($args) = _parse_gemma_value(\$t);
        return undef unless ref $args eq 'HASH' && $t =~ /\G\s*\z/gc;
        return { type => 'function', function => { name => $name, arguments => $args } };
    }
    if ($t =~ /<function=([^>\n]+)>(.*?)(?:<\/function>|\z)/s) {
        my ($name, $body, %args) = ($1, $2);
        $args{$1} = $2 while $body =~ /<parameter=([^>\n]+)>\n?(.*?)\n?<\/parameter>/sg;
        return { type => 'function', function => { name => $name, arguments => \%args } };
    }
    require JSON::PP;
    my $j = eval { JSON::PP->new->decode($t) };
    # Llama 3 writes "parameters" (small models sometimes inside {"function": {...}}, as the tool definitions are)
    $j = $j->{function} if ref $j eq 'HASH' && !defined $j->{name} && ref $j->{function} eq 'HASH';
    return undef unless ref $j eq 'HASH' && defined $j->{name} && !ref $j->{name};
    my $args = $j->{arguments} // $j->{parameters} // {};
    $args = eval { JSON::PP->new->decode($args) } // $args unless ref $args;  # arguments as a JSON string
    return { type => 'function', function => { name => $j->{name}, arguments => $args } };
}

# Gemma-4's argument syntax, from pos($$t) on: <|"|>string<|"|>, {key:value,...} (keys bare or quoted),
# [value,...], true / false / null, numbers, and other bare text up to the next , } or ] as a string. Returns
# the value as a one-element list; an empty list (and pos unchanged) when it does not parse
my $GQ = '<|"|>';
sub _parse_gemma_value {
    my ($t) = @_;
    my $at = pos($$t) // 0;
    my $end = qr/(?=\s*(?:[,}\]]|\z))/;
    $$t =~ /\G\s*/gc;
    return $1 if $$t =~ /\G\Q$GQ\E(.*?)\Q$GQ\E/gcs;
    if ($$t =~ /\G([{\[])/gc) {
        my ($obj, %h, @a) = ($1 eq '{');
        my $close = $obj ? '}' : ']';
        return $obj ? \%h : \@a if $$t =~ /\G\s*\Q$close\E/gc;
        while (1) {
            my $k;
            if ($obj) {
                $$t =~ /\G\s*/gc;
                if ($$t =~ /\G\Q$GQ\E(.*?)\Q$GQ\E\s*:/gcs || $$t =~ /\G([^:{}\[\],]+?)\s*:/gc) { $k = $1 }
                else { last }
            }
            my @v = _parse_gemma_value($t) or last;
            $obj ? ($h{$k} = $v[0]) : push @a, $v[0];
            next if $$t =~ /\G\s*,/gc;
            return $obj ? \%h : \@a if $$t =~ /\G\s*\Q$close\E/gc;
            last;
        }
    } elsif ($$t =~ /\G(true|false|null)$end/gc) {
        require JSON::PP;
        return $1 eq 'null' ? undef : $1 eq 'true' ? JSON::PP::true() : JSON::PP::false();
    } elsif ($$t =~ /\G(-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][-+]?\d+)?)$end/gc) {
        return 0 + $1;
    } elsif ($$t =~ /\G([^,{}\[\]]+?)(?=\s*[,}\]])/gc) {
        return $1;
    }
    pos($$t) = $at;
    return;
}

# ROCm::Inference::LoopGuard: finds a reply that repeats one stretch of text for ever (a model that writes the same
# line again and again). Text based and cheap: fed the reply's pieces as they stream (feed($text, $kind), kind
# reasoning, content or tool_call), it keeps the last 24000 characters of the current kind and checks them each time
# 128 more characters came. A repeat is looked for with a period of at most 1000 characters: the last 64 characters
# are searched for earlier (rindex), each earlier place (at most 8) is a candidate period, and the candidate is
# verified by the text repeating before it. Two rules: "prose" (a reasoning, or content outside a code fence, whose
# period has at least two words of two or more letters) loops when it repeats 24 times over 400 characters, or has a
# period of 200 characters or more and repeats 8 times; anything else (a tool call, code, tables, rows of zeros)
# only when it covers 12000 characters and repeats 24 times, so that a code listing that repeats a line is left alone.
package ROCm::Inference::LoopGuard;

use strict;
use warnings;

my $KEEP = 24000;   # characters kept of the current kind
my $EVERY = 128;    # new characters between two checks
my $TAIL = 64;      # characters searched for earlier
my $MAX_PERIOD = 1000;
my $MAX_CANDIDATES = 8;

sub new { return bless { buf => '', kind => undef, since => 0, fence => 0, tail => '' }, shift }

sub reset {
    my ($self) = @_;
    $self->{$_} = $_ eq 'buf' || $_ eq 'tail' ? '' : 0 for qw(buf since fence tail);
    $self->{kind} = undef;
    return;
}

sub feed {
    my ($self, $text, $kind) = @_;
    $text //= '';
    $kind //= 'content';
    if (!defined $self->{kind} || $self->{kind} ne $kind) {  # a change of kind starts over
        $self->reset;
        $self->{kind} = $kind;
    }
    # the code fences of the content (a ``` split over two pieces counts too: the last two characters are kept)
    if ($kind eq 'content') {
        my $scan = $self->{tail} . $text;
        my $at = 0;
        while (($at = index($scan, '```', $at)) >= 0) { $self->{fence} = !$self->{fence}; $at += 3 }
        $self->{tail} = substr($scan, -2) // '';
    }
    $self->{buf} .= $text;
    substr($self->{buf}, 0, length($self->{buf}) - $KEEP, '') if length $self->{buf} > $KEEP;
    $self->{since} += length $text;
    return undef if $self->{since} < $EVERY;
    $self->{since} = 0;
    return $self->_check;
}

# the loop in the buffer, or undef: { period, repeats, kind }
sub _check {
    my ($self) = @_;
    my $buf = $self->{buf};
    my $len = length $buf;
    return undef if $len < $TAIL + 1;
    my $tail = substr($buf, -$TAIL);
    my $from = $len - $TAIL - 1;  # the earlier places of the tail, the nearest first
    for (1 .. $MAX_CANDIDATES) {
        my $at = rindex($buf, $tail, $from);
        last if $at < 0;
        my $p = $len - $TAIL - $at;
        last if $p > $MAX_PERIOD;
        my $hit = $self->_period($p);
        return $hit if $hit;
        $from = $at - 1;
        last if $from < 0;
    }
    return undef;
}

# the period $p of the buffer's end: how many whole copies of its last $p characters the text ends with, and
# whether they are a loop by the rules
sub _period {
    my ($self, $p) = @_;
    my $buf = $self->{buf};
    my $len = length $buf;
    my $unit = substr($buf, -$p);
    my $repeats = 1;
    $repeats++ while ($repeats + 1) * $p <= $len && substr($buf, -($repeats + 1) * $p, $p) eq $unit;
    return undef if $repeats < 2;
    my $covered = $repeats * $p;
    my $kind = $self->{kind};
    my $prose = $kind eq 'reasoning' || ($kind eq 'content' && !$self->{fence});
    my $loop;
    if ($prose) {
        my $one = () = $unit =~ /\p{L}{2,}/g;
        my $two = () = ($unit x 2) =~ /\p{L}{2,}/g;  # the period doubled: a rotation of it counts the same
        if ($one >= 2 && $two >= 3) {
            $loop = ($repeats >= 24 && $covered >= 400) || ($p >= 200 && $repeats >= 8);
        } else {
            $loop = $covered >= 12000 && $repeats >= 24;
        }
    } else {
        $loop = $covered >= 12000 && $repeats >= 24;
    }
    return $loop ? { period => $p, repeats => $repeats, kind => $kind } : undef;
}

package ROCm::Inference;

# chat($model, \@messages, \%options): render the conversation, then generate the assistant's reply, reusing
# what the model already holds of the same conversation (reuse_prefix). The reply is split into its reasoning
# (the <think> block), its content and its tool calls. Returns the content, and in list context also the stop
# reason and the reply as a message ({ role => 'assistant', content, reasoning_content, tool_calls }) to push
# onto @messages for the next turn. %options: those of generate (on_token, max_new_tokens, temperature, stop,
# ...), template variables in vars => { enable_thinking => 0, tools => [...], ... }, and
#   on_delta => sub { my ($text, $kind) = @_; return $stop }   the reply streamed by kind (see _reply_splitter)
#   max_thinking_tokens => $n   close the reasoning after $n tokens and go on with the answer
sub chat {
    my ($m, $messages, $opts) = @_;
    my %o = %{ $opts // {} };
    my %vars = %{ delete $o{vars} // {} };
    my ($on_delta, $budget, $on_token) = delete @o{qw(on_delta max_thinking_tokens on_token)};
    my ($loop_guard, $on_loop) = delete @o{qw(loop_guard on_loop)};
    my ($images, $vision) = delete @o{qw(images vision)};
    my $text = chat_render($m, $messages, %vars);
    # Does the generation prompt open the reasoning (Qwen3.5+ with thinking on ends it with "<think>\n")?
    my $tags = reply_tags($m);
    my ($open, $close, $closing) = @{ $tags->{reasoning} };
    my $history = eval { chat_render($m, $messages, %vars, add_generation_prompt => 0) } // '';
    my $gen = index($text, $history) == 0 ? substr($text, length $history) : $text;
    # the loop guard (ROCm::Inference::LoopGuard) reads the pieces as the splitter gives them; $st->{loop} is the loop
    my $st = { guard => $loop_guard ? ROCm::Inference::LoopGuard->new : undef, tokens => 0 };
    my $split = _reply_splitter(rindex($gen, $open) > rindex($gen, $close) ? 'reasoning' : 'content', sub {
        my ($t, $k) = @_;
        if ($st->{guard} && !$st->{loop} && (my $hit = $st->{guard}->feed($t, $k))) {
            $st->{loop} = { %$hit, tokens => $st->{tokens} };  # (on_loop: the tokens so far, for its log line)
            $on_loop->($st->{loop}) if $on_loop;
        }
        return $on_delta ? $on_delta->($t, $k) : 0;
    }, $tags);

    my ($max, $thinking, @ids, $reason, $looped, $repeat) = ($o{max_new_tokens} // 256, 0, undef, undef, 0);
    my %g = (reuse_prefix => 1, %o);
    my $prompt = tokenize($m, $text);
    if ($images && @$images) {
        # an image chat: the images' features and M-RoPE positions are the prompt's overrides, and its prefix is reused by
        # the images' keys
        croak 'ROCm::Inference::chat: images need a vision model (vision => vision_load($mmproj))' unless $vision;
        $prompt = tokenize($m, image_text($vision, $text)) if $vision->{kind} eq 'gemma3';
        $prompt = image_prompt($m, $vision, $prompt, $images, reuse => $g{reuse_prefix});
    }
    while (1) {
        my ($stopped, $budget_hit) = (0, 0);
        $g{max_new_tokens} = $max - @ids;
        $g{on_token} = sub {
            my ($tok, $piece) = @_;
            ++$st->{tokens} if $tok >= 0;
            $stopped = 1 if $on_token && $on_token->($tok, $piece);
            $stopped = 1 if $split->{feed}->($piece);
            # a loop in the reasoning is closed as an exhausted budget is (once: the second one ends the reply)
            if (my $lp = $st->{loop}) {  # the reasoning's loop is closed below (once); any other ends the reply
                if ($lp->{kind} eq 'reasoning' && !$looped) { $budget_hit = 1 } else { $stopped = 1 }
            }
            $budget_hit = 1 if defined $budget && $tok >= 0 && $split->{kind}->() eq 'reasoning' && ++$thinking >= $budget;
            return $stopped || $budget_hit;
        };
        my ($ids, $why) = generate($m, $prompt, \%g);
        push @ids, @$ids;
        $reason = $why;
        if (my $lp = $st->{loop}) {
            if ($lp->{kind} ne 'reasoning' || $looped) { $repeat = $lp; $reason = STOP_REPEAT(); last }
        }
        last unless $budget_hit && !$stopped && $why == STOP_CALLBACK() && @ids < $max;
        # Out of thinking budget (or a loop in the reasoning): close the reasoning as the model would and continue
        # with the answer, right after the tokens generated so far
        $closing //= $close;
        $prompt = _text_ids($m, $closing);
        $split->{feed}->($closing);
        $budget = undef;
        if ($st->{loop}) { $looped = 1; $st->{loop} = undef; $st->{guard}->reset }
        $g{reuse_prefix} = 0;
    }
    my $msg = $split->{finish}->();
    $msg = _repeat_msg($msg, $repeat, $looped) if $repeat;
    return wantarray ? ($msg->{content}, $reason, $msg) : $msg->{content};
}

# A reply the loop guard ended (STOP_REPEAT): the message with its repetition, and no tool call when the loop was in
# one (a half-written call must never run). $looped: the reasoning had looped before and was closed (after_reasoning)
sub _repeat_msg {
    my ($msg, $lp, $looped) = @_;
    delete @$msg{qw(tool_calls invalid_tool_calls)} if $lp->{kind} eq 'tool_call';
    $msg->{repetition} = { period => $lp->{period}, repeats => $lp->{repeats}, kind => $lp->{kind},
                           ($looped ? (after_reasoning => 1) : ()) };
    return $msg;
}

# Text in the middle of a sequence as tokens: without the BOS tokenize adds for models that want one (Gemma)
sub _text_ids {
    my ($m, $text) = @_;
    my $ids = tokenize($m, $text);
    shift @$ids if @$ids && $ids->[0] == bos_id($m);
    return $ids;
}

# stream_begin($m, \@prompt, \%options): generation one token per step on the current sequence (seq_select), so
# that several sequences can be interleaved; generate's options but on_token. $stream->step returns ($token, $text,
# $going, $reason): the token (-1: none), the text ready with it, false once it has stopped (why: STOP_*).
sub stream_begin {
    my ($m, $prompt, $opts) = @_;
    my $p = _stream_begin($m, $prompt, $opts);
    return bless { p => $p, m => $m }, 'ROCm::Inference::Stream';
}

# vision_load($mmproj): the vision tower (rocm-convert --mmproj) as a ROCm::Inference::Vision object; $v->info is
# (n_out, merge, patch, temporal, mean, std); $v->pixels($bytes) runs the image processor on an image file's bytes and
# returns (packed float rows, grid_h, grid_w); $v->encode($rows, $h, $w) the merged features (packed floats).
sub vision_load {
    my ($path) = @_;
    return ROCm::Inference::Vision->new($path);
}

# image_prompt($m, $vision, \@ids, \@images, %o): the prompt's token ids with each <|image_pad|> expanded to its image's
# token count, the images (file bytes, in the order of their pads) encoded and registered (set_mm_rows) for the next
# prefill, with the M-RoPE positions. Returns the expanded ids.
# reuse => 1: the ids are for a generate or stream_begin with reuse_prefix, the prompt's prefix taken from the sequence or
# the store by the images' keys, and only an image with rows after it goes through the tower. Without: the prompt is
# prefilled from position 0 (after a reset). @LAST_IMAGES: the images the tower read, and the prompt's.
our @LAST_IMAGES = (0, 0);
sub image_prompt {
    my ($m, $v, $ids, $images, %o) = @_;
    return image_prompt_gemma(@_) if $v->{kind} eq 'gemma4';
    return image_prompt_gemma3(@_) if $v->{kind} eq 'gemma3';
    my $pad = tokenize($m, '<|image_pad|>');
    croak 'ROCm::Inference::image_prompt: the tokenizer has no <|image_pad|>' unless @$pad == 1;
    $pad = $pad->[0];
    my @pads = grep { $ids->[$_] == $pad } 0 .. $#$ids;
    croak sprintf('ROCm::Inference::image_prompt: %d image pads in the prompt, %d images', scalar @pads, scalar @$images)
        unless @pads == @$images;
    my ($n_out, $merge) = $v->info;
    my (@out, @hw, @runs);
    my $last = 0;
    for my $i (0 .. $#pads) {
        my $bytes = $images->[$i];
        my $key = $v->image_key($bytes);
        my $px;  # [rows, grid h, grid w]: the processor's, run once, and not at all for an image known and reused
        my $size = $v->{sizes}{$key} //= do { $px = [ $v->pixels($bytes) ]; [ @$px[1, 2] ] };
        my ($gh, $gw) = @$size;
        push @out, @$ids[$last .. $pads[$i] - 1];
        push @runs, [ scalar @out, ($gh / $merge) * ($gw / $merge), $key, sub { $v->encode(@{ $px // [ $v->pixels($bytes) ] }) } ];
        push @out, ($pad) x $runs[-1][1];
        push @hw, $gh, $gw;
        $last = $pads[$i] + 1;
    }
    push @out, @$ids[$last .. $#$ids];
    my ($pos3) = _mrope_positions(\@out, \@hw, $merge, $pad);
    return _image_rows($m, $v, \@out, \@runs, $pos3, $o{reuse});
}

# The image rows of an expanded prompt (\@out) registered for its prefill. @$runs: [position, rows, the image's key, a sub
# that gives its features]. An image's rows are the pad token in the prompt, and in the keys the engine compares, 8 words
# (< 0) of the image's key over and over: any 8 rows tell two images apart as their hashes do.
sub _image_rows {
    my ($m, $v, $out, $runs, $pos3, $reuse) = @_;
    my ($n, $E, $n_out) = (scalar @$out, hidden_size($m), $v->n_out);
    croak "ROCm::Inference::image_prompt: the vision tower's output ($n_out) is not the model's width ($E)" unless $n_out == $E;
    my ($start, $keys, $use) = (0, undef, "\0" x $n);
    substr($use, $_->[0], $_->[1]) = "\1" x $_->[1] for @$runs;
    if ($reuse) {
        $keys = pack 'l<*', @$out;
        for my $r (@$runs) {
            my $k = pack 'l<8', map { -1 - ($_ >> 1) } unpack 'L<8', $r->[2];
            substr($keys, 4 * $r->[0], 4 * $r->[1]) = substr($k x (1 + int($r->[1] / 8)), 0, 4 * $r->[1]);
        }
        $start = prompt_reuse($m, $keys);
        $start = $n - 1 if $start > $n - 1;
    }
    my ($rows, $read) = ('', 0);
    for my $r (@$runs) {
        my ($at, $len, undef, $encode) = @$r;
        next if $at + $len <= $start;
        my $feat = $encode->();
        croak sprintf('ROCm::Inference::image_prompt: the vision tower gave %d bytes for %d rows of %d', length $feat, $len, $E)
            unless length $feat == 4 * $E * $len;
        $rows .= $at < $start ? substr($feat, 4 * $E * ($start - $at)) : $feat;
        ++$read;
    }
    @LAST_IMAGES = ($read, scalar @$runs);
    prompt_keys($m, $keys // '');
    eval { set_mm_rows($m, $start, $n - $start, $rows, substr($use, $start), defined $pos3 ? substr($pos3, 24 * $start) : undef); 1 } or do {
        my $why = $@;
        prompt_keys($m, '');  # (not the next prompt's)
        die $why;
    };
    return $out;
}

# image_prompt_gemma($m, $vision, \@ids, \@images, %o): Gemma 4's placeholders. Each image's <|image|> token becomes what the
# processor writes: the begin token, one image token per soft token (its features as the rows set_mm_rows gives), the end token.
# The picture's rows come from the tower (gemma_pixels, gemma_encode). No M-RoPE positions: the rows take plain RoPE.
sub image_prompt_gemma {
    my ($m, $v, $ids, $images, %o) = @_;
    my ($pad, $boi, $eoi) = map { _text_ids($m, $_) } '<|image|>', '<|image>', '<image|>';  # (no BOS)
    croak 'ROCm::Inference::image_prompt: the tokenizer has no single <|image|>, <|image>, <image|>'
        unless @$pad == 1 && @$boi == 1 && @$eoi == 1;
    ($pad, $boi, $eoi) = ($pad->[0], $boi->[0], $eoi->[0]);
    my @pads = grep { $ids->[$_] == $pad } 0 .. $#$ids;
    croak sprintf('ROCm::Inference::image_prompt: %d image pads in the prompt, %d images', scalar @pads, scalar @$images)
        unless @pads == @$images;
    my (@out, @runs);
    my $last = 0;
    for my $i (0 .. $#pads) {
        my $bytes = $images->[$i];
        my $key = $v->image_key($bytes);
        my $px;  # [rows, positions, soft tokens]
        my $n_soft = $v->{sizes}{$key} //= do { $px = [ $v->gemma_pixels($bytes) ]; $px->[2] };
        push @out, @$ids[$last .. $pads[$i] - 1], $boi;
        push @runs, [ scalar @out, $n_soft, $key, sub { $v->gemma_encode(@{ $px // [ $v->gemma_pixels($bytes) ] }) } ];
        push @out, ($pad) x $n_soft, $eoi;
        $last = $pads[$i] + 1;
    }
    push @out, @$ids[$last .. $#$ids];
    return _image_rows($m, $v, \@out, \@runs, undef, $o{reuse});
}

# image_prompt_gemma3($m, $vision, \@ids, \@images, %o): Gemma 3's placeholders, as its processor writes them: each
# <start_of_image> is "\n\n<start_of_image>", one <image_soft_token> per soft token (256; the tower's rows, set_mm_rows),
# "<end_of_image>\n\n". The ids are those of the text with that done (chat tokenizes it so: gemma3_text), so the
# blank lines join the text's newlines as the processor's do; here the begin token is followed by its end token, and the
# soft tokens go between them.
sub image_text { my ($v, $text) = @_; return $v->{kind} eq 'gemma3' ? gemma3_text($text) : $text }
sub gemma3_text { my ($text) = @_; $text =~ s/<start_of_image>/\n\n<start_of_image><end_of_image>\n\n/g; return $text }
sub image_prompt_gemma3 {
    my ($m, $v, $ids, $images, %o) = @_;
    my ($pad, $boi, $eoi) = map { _text_ids($m, $_) } '<image_soft_token>', '<start_of_image>', '<end_of_image>';
    croak 'ROCm::Inference::image_prompt: the tokenizer has no single <image_soft_token>, <start_of_image>, <end_of_image>'
        unless @$pad == 1 && @$boi == 1 && @$eoi == 1;
    ($pad, $boi, $eoi) = ($pad->[0], $boi->[0], $eoi->[0]);
    my @at = grep { $ids->[$_] == $boi && ($ids->[$_ + 1] // -1) == $eoi } 0 .. $#$ids;
    croak sprintf('ROCm::Inference::image_prompt: %d images in the prompt, %d given', scalar @at, scalar @$images)
        unless @at == @$images;
    my $n = $v->gemma3_n_soft;
    my (@out, @runs);
    my $last = 0;
    for my $i (0 .. $#at) {
        my $bytes = $images->[$i];
        push @out, @$ids[$last .. $at[$i]];
        push @runs, [ scalar @out, $n, $v->image_key($bytes), sub { $v->gemma3_encode($bytes) } ];
        push @out, ($pad) x $n;
        $last = $at[$i] + 1;
    }
    push @out, @$ids[$last .. $#$ids];
    return _image_rows($m, $v, \@out, \@runs, undef, $o{reuse});
}

package ROCm::Inference::Vision;

sub new {
    my ($class, $path) = @_;
    my ($arch) = ROCm::Inference::_vision_arch($path);
    if ($arch eq 'gemma3_vision') {
        my $p = ROCm::Inference::_g3v_open($path);
        return bless { kind => 'gemma3', p => $p, path => $path, info => [ ROCm::Inference::_g3v_info($p) ] }, $class;
    }
    if ($arch eq 'gemma4_vision') {
        my $p = ROCm::Inference::_g4v_open($path);
        return bless { kind => 'gemma4', p => $p, path => $path, info => [] }, $class;
    }
    my $p = ROCm::Inference::_vision_open($path);
    my @info = ROCm::Inference::_vision_info($p);
    return bless { kind => 'qwen', p => $p, path => $path, info => \@info }, $class;
}

# Gemma 4: the picture's pixel rows and positions (the processor), and the soft tokens (the device tower)
sub gemma_pixels { my ($v, $bytes) = @_; return ROCm::Inference::_g4v_pixels($bytes, ROCm::Inference::_g4v_max_soft($v->{p})) }
sub gemma_encode { my ($v, $rows, $pos, $n_soft) = @_; return ROCm::Inference::_g4v_encode($v->{p}, $rows, $pos, $n_soft) }

# image_key($bytes): what the image's rows are known by in the KV cache and the block store (32 bytes): the hash of the
# file's bytes and of what turns them into rows: the tower (its file's size and first 4 MB, as the store knows a model) and
# the processor (IMAGE_ROWS: to be raised when a change to either gives other rows for the same file)
use constant IMAGE_ROWS => 'image rows v2';
sub image_key {
    my ($v, $bytes) = @_;
    $v->{id} //= do {
        open my $fh, '<:raw', $v->{path} or die "vision tower $v->{path}: $!\n";
        my $n = read $fh, my $head, 4 << 20;
        die "vision tower $v->{path}: $!\n" unless $n;
        my $size = -s $fh;
        close $fh or die "vision tower $v->{path}: $!\n";
        Digest::SHA::sha256(join "\0", IMAGE_ROWS, $size, $head);
    };
    $v->{sizes} = {} if keys %{ $v->{sizes} // {} } > 1000;  # (the known images' sizes: image_prompt)
    return Digest::SHA::sha256($v->{id} . $bytes);
}

sub info { @{ $_[0]{info} } }
sub n_out { $_[0]{kind} eq 'gemma4' ? ROCm::Inference::_g4v_text_hidden($_[0]{p}) : $_[0]{info}[0] }
# Gemma 3: a picture's soft tokens (the processor and the device tower), and how many a picture gives
sub gemma3_encode { my ($v, $bytes) = @_; return ROCm::Inference::_g3v_encode($v->{p}, $bytes) }
sub gemma3_n_soft { $_[0]{info}[1] }

# the image processor: ($rows, $grid_h, $grid_w) for an image file's bytes. The pixel bounds: at least 65536 pixels (a smaller
# picture is enlarged); no maximum unless max_pixels is given (or the tower's own, set by its owner: OCRChat), so a bigger
# picture keeps its size (the processor's 16 MP default is not applied: 2026-12-04). 1e18 is the C side's "no maximum".
sub pixels {
    my ($v, $bytes, %o) = @_;
    my ($n_out, $merge, $patch, $temporal, $mean, $sd) = @{ $v->{info} };
    return ROCm::Inference::_image_pixels($bytes, $patch, $merge, $temporal, $mean, $sd, $o{min_pixels} // $v->{min_pixels} // 65536,
                                          $o{max_pixels} // $v->{max_pixels} // 1e18);
}

sub encode {
    my ($v, $rows, $h, $w) = @_;
    return ROCm::Inference::_vision_encode($v->{p}, $rows, $h, $w);
}

sub DESTROY {
    my ($v) = @_;
    ROCm::Inference::_g4v_close($v->{p}) if $v->{p} && $v->{kind} eq 'gemma4';
    ROCm::Inference::_g3v_close($v->{p}) if $v->{p} && $v->{kind} eq 'gemma3';
    ROCm::Inference::_vision_close($v->{p}) if $v->{p} && $v->{kind} eq 'qwen';
    $v->{p} = 0;
}

package ROCm::Inference;

# whisper_load($gguf): the speech recognizer (rocm-convert of a Whisper checkpoint) as a ROCm::Inference::Whisper object;
# $w->transcribe($wav_bytes, language => 'en') returns the text (UTF-8) and in list context its token count. A WAV file
# of up to 30 s (PCM 8 to 32 bits or float, any rate: 16 kHz mono after the decode). The text keeps its leading space.
sub whisper_load {
    my ($path) = @_;
    return ROCm::Inference::Whisper->new($path);
}

package ROCm::Inference::Whisper;

sub new {
    my ($class, $path) = @_;
    my $h = ROCm::Inference::_whisper_open($path);
    return bless { h => $h, path => $path }, $class;
}

# $w->transcribe($wav, language => 'en', task => 'transcribe' | 'translate'): any length of audio (long-form: windows of
# 30 s, decoded with timestamps and conditioned on the text so far, seek at the last complete segment); the text in UTF-8
sub transcribe {
    my ($w, $wav, %o) = @_;
    my ($text, $n) = ROCm::Inference::_whisper_transcribe($w->{h}, $wav, $o{language}, $o{task});
    return wantarray ? ($text, $n) : $text;
}

# $w->start($wav, language => 'en', task => ...): the same transcription on the model's background thread (the WAV is decoded there
# too): 1 when it started, 0 while another runs. poll: 0 running, 1 done, -1 failed, 2 none. take: the finished text (and in list
# context its token count); it dies on a failure, or when no transcription is finished. cancel: 1 when the running transcription
# will stop (at its next token or window: it then fails, "the transcription was cancelled", unless it finished first), 0 when none
# runs. The model's close (DESTROY) cancels a running one and waits for it.
sub start {
    my ($w, $wav, %o) = @_;
    die "whisper: the audio is empty\n" unless defined $wav && length $wav;
    return ROCm::Inference::_whisper_start($w->{h}, $wav, $o{language}, $o{task}) == 0 ? 1 : 0;
}

sub poll { ROCm::Inference::_whisper_poll($_[0]{h}) }

sub cancel { ROCm::Inference::_whisper_cancel($_[0]{h}) == 0 ? 1 : 0 }

sub take {
    my ($w) = @_;
    my ($text, $n) = ROCm::Inference::_whisper_take($w->{h});
    return wantarray ? ($text, $n) : $text;
}

sub DESTROY {
    my ($w) = @_;
    ROCm::Inference::_whisper_close($w->{h}) if $w->{h};
    $w->{h} = 0;
}

# nemotron_load($gguf): the live speech model (nvidia/nemotron-speech-streaming-en-0.6b, rocm-convert's F32 GGUF, PLAN.md item 22)
# as a ROCm::Inference::Nemotron: $m->stream($lookahead) starts a live stream (its look-ahead in encoder frames of 80 ms: 0, 1, 6 or
# 13; 1 by default, 160 ms).
package ROCm::Inference;

sub nemotron_load {
    my ($path) = @_;
    return ROCm::Inference::Nemotron->new($path);
}

package ROCm::Inference::Nemotron;

sub new {
    my ($class, $path) = @_;
    my $h = ROCm::Inference::_nemotron_open($path);
    my $m = bless { h => $h, path => $path, prompts => 0, locales => [], id_of => {}, name_of => {} }, $class;
    my ($n, $default) = ROCm::Inference::_nemotron_prompt_info($h);
    if ($n) {  # the language prompts: the locales in the table's order (an alias shares its id with its locale)
        $m->{prompts} = $n;
        $m->{default} = $default;
        for (my $i = 0; ; ++$i) {
            my ($name, $id) = ROCm::Inference::_nemotron_locale_at($h, $i);
            last unless defined $name;
            push @{ $m->{locales} }, $name;
            $m->{id_of}{$name} //= $id;
            $m->{name_of}{$id} //= $name;
        }
    }
    return $m;
}

# The language prompts (the 40-locale successor; PLAN.md item 22): languages lists the locales the model takes (none for a model
# without prompts), prompt_id maps a locale to its prompt id (undef for one it does not take), default_prompt is the id a stream
# starts on, and default_language is its locale (auto for the successor).
sub languages { @{ $_[0]{locales} } }
sub prompt_id { my ($m, $locale) = @_; defined $locale ? $m->{id_of}{$locale} : undef }
sub default_prompt { $_[0]{prompts} ? $_[0]{default} : undef }
sub default_language { $_[0]{prompts} ? $_[0]{name_of}{ $_[0]{default} } : undef }

# The look-aheads a stream takes (the frames of 80 ms it looks ahead: 0, 1, 6 or 13 for the English model; 0, 3, 6 or 13 for the
# successor). The stream's default when none is named: 1 for the English model (160 ms, PLAN.md item 22), the checkpoint's own
# default for a model with language prompts (3 for the successor).
sub lookaheads { my ($m) = @_; grep { $m->lookahead_ok($_) } 0 .. 13 }
sub lookahead_ok { my ($m, $la) = @_; ROCm::Inference::_nemotron_lookahead_ok($m->{h}, $la) }
sub default_lookahead { ROCm::Inference::_nemotron_default_lookahead($_[0]{h}) }
sub stream_lookahead { my ($m) = @_; $m->{prompts} ? $m->default_lookahead : 1 }

sub stream {  # revise_window: the revision tier's window in encoder frames of 80 ms (0, the default: the tier is off; 14 or more to turn it on)
              # language: the locale the stream is in (a model with prompts; the model's default when none is named)
    my ($m, $lookahead, %o) = @_;
    return ROCm::Inference::Nemotron::Stream->new($m, $lookahead // $m->stream_lookahead, $o{revise_window} // 0, $o{language});
}

sub DESTROY {
    my ($m) = @_;
    ROCm::Inference::_nemotron_close($m->{h}) if $m->{h};
    $m->{h} = 0;
}

# A live stream. The audio goes in as PCM16 (mono, 16 kHz, little-endian): start($pcm16, final => 1) pushes it on the model's background
# thread and returns 1 when the push started, 0 while another one runs (on this stream or another of the model). job: 0 running, 1
# done, -1 failed, 2 none. take: the finished push's encoder frames (80 ms each); it dies on a failure. events: the tokens committed
# since the last call, as [id, frame] pairs. text: the committed text (UTF-8). ended: 1 once the final audio is pushed and encoded. The
# stream keeps its model.
package ROCm::Inference::Nemotron::Stream;

sub new {
    my ($class, $model, $lookahead, $window, $language) = @_;
    my $h = ROCm::Inference::_nemotron_session_new($model->{h}, $lookahead);
    my $s = bless { h => $h, model => $model, lookahead => $lookahead }, $class;
    $s->{language} = $model->default_language;  # the decoder starts on the model's default
    if (defined $language) {                    # the language is set before any push
        my $id = $model->prompt_id($language);
        die "nemotron: the model has no language '$language'\n" unless defined $id;
        ROCm::Inference::_nemotron_session_set_prompt($model->{h}, $h, $id);
        $s->{language} = $language;
    }
    ROCm::Inference::_nemotron_session_set_revision($model->{h}, $h, $window) if $window;
    return $s;
}

# the locale the stream is in: the one it was opened with, or the model's default; undef for a model without prompts
sub language { $_[0]{language} }

sub start {
    my ($s, $pcm16, %o) = @_;
    die "nemotron: the audio is not PCM16 (an even number of bytes)\n" unless defined $pcm16 && length($pcm16) % 2 == 0;
    my $samples = pack('f*', map { $_ / 32768 } unpack('s<*', $pcm16));
    return ROCm::Inference::_nemotron_session_begin($s->{model}{h}, $s->{h}, $samples, $o{final} ? 1 : 0) == 0 ? 1 : 0;
}

sub job   { ROCm::Inference::_nemotron_session_job($_[0]{h}) }
sub take  { ROCm::Inference::_nemotron_session_take($_[0]{h}) }
sub text  { ROCm::Inference::_nemotron_session_text($_[0]{model}{h}, $_[0]{h}) }
sub tentative { ROCm::Inference::_nemotron_session_tentative($_[0]{model}{h}, $_[0]{h}) }
sub ended { ROCm::Inference::_nemotron_session_ended($_[0]{h}) }
sub frames { ROCm::Inference::_nemotron_session_frames($_[0]{h}) }

sub events {
    my ($s) = @_;
    my @p = ROCm::Inference::_nemotron_session_poll($s->{h});
    return map { [ $p[2 * $_], $p[2 * $_ + 1] ] } 0 .. @p / 2 - 1;
}

sub DESTROY {
    my ($s) = @_;
    ROCm::Inference::_nemotron_session_free($s->{h}) if $s->{h};
    $s->{h} = 0;
}

# the tentative tokens since the revision (their [id, frame] pairs, as events gives the committed ones): the tail, then the live
# tokens after the overlap with it; empty with no revision tier
sub tentative_tokens {
    my ($s) = @_;
    my @p = ROCm::Inference::_nemotron_session_tentative_tokens($s->{model}{h}, $s->{h});
    return map { [ $p[2 * $_], $p[2 * $_ + 1] ] } 0 .. @p / 2 - 1;
}

# The word events of a live stream (PLAN.md item 22, L5). A word has an id (word), its text, its start and end in ms (its encoder
# frames of 80 ms: the first and the last token's frame) and a status: final (committed: it never changes), tentative (shown; a
# revision may change it) or revised (a tentative word that a revision replaces). A word event is { kind => 'word', word, text,
# start_ms, end_ms, status, replaces, after }: it replaces the word named by replaces, or, with replaces undef, goes after the word
# named by after (undef: at the start). { kind => 'removed', word } drops a tentative word that no revision keeps. Replayed in
# order, the events give the stream's words: a replacement takes the replaced word's place, an insertion follows its after word,
# a removal deletes. update() takes the committed tokens since the last call, the tentative tokens, and whether the stream has
# ended, and returns the events. Words are final when the revision tier is off once the next word starts (or the stream ends),
# and when it is on, at once (a revision commits whole words).
package ROCm::Inference::Nemotron::Words;

sub new {
    my ($class, $model, $revising) = @_;
    return bless { m => $model->{h}, revising => $revising ? 1 : 0, list => [], next_id => 1, open => [] }, $class;
}

# the words as they stand, in order: { word, text, start_ms, end_ms, status }
sub list {
    my ($self) = @_;
    return map { +{ %$_ } } @{ $self->{list} };
}

# the [id, frame] tokens grouped into words (a word starts at a token that begins one)
sub _words_of {
    my ($self, $pairs) = @_;
    my @w;
    for my $p (@$pairs) {
        push @w, [] if !@w || ROCm::Inference::_nemotron_token_starts_word($self->{m}, $p->[0]) == 1;
        push @{ $w[-1] }, $p;
    }
    return @w;
}

# a word's record (no id yet): its text, its times and its status
sub _record {
    my ($self, $toks, $status) = @_;
    my $text = ROCm::Inference::_nemotron_tokens_text($self->{m}, map { $_->[0] } @$toks);
    return { text => $text, start_ms => $toks->[0][1] * 80, end_ms => ($toks->[-1][1] + 1) * 80, status => $status };
}

sub update {
    my ($self, $committed, $tentative, $ended) = @_;

    # the committed words: final, except (with no revision tier) the last one while the next word may go on from it
    my @w = $self->_words_of([ @{ $self->{open} }, @$committed ]);
    my $open = !$self->{revising} && !$ended && @w ? pop @w : undef;
    $self->{open} = $open // [];
    my @new = map { $self->_record($_, 'final') } @w;
    my @tent = (($open ? ($self->_record($open, 'tentative')) : ()), map { $self->_record($_, 'tentative') } $self->_words_of($tentative));
    my @N = (@new, @tent);

    # the words shown before this update: the finals (kept as they are), then the tentative ones, which the new ones replace
    my @old = @{ $self->{list} };
    my $keep = grep { $_->{status} eq 'final' } @old;
    my @O = @old[$keep .. $#old];
    my ($n, $m) = (scalar @O, scalar @N);
    my $same = sub { $N[$_[1]]{status} ne 'final' && $O[$_[0]]{text} eq $N[$_[1]]{text} };

    # the longest common subsequence of the tentative words that stay (same text, still tentative)
    my @L = map { [ (0) x ($m + 1) ] } 0 .. $n;
    for (my $i = $n - 1; $i >= 0; --$i) {
        for (my $j = $m - 1; $j >= 0; --$j) {
            $L[$i][$j] = $same->($i, $j) ? $L[$i + 1][$j + 1] + 1
                : $L[$i + 1][$j] >= $L[$i][$j + 1] ? $L[$i + 1][$j] : $L[$i][$j + 1];
        }
    }
    my @match;  # [old, new] pairs, in order
    my ($i, $j) = (0, 0);
    while ($i < $n && $j < $m) {
        if ($same->($i, $j) && $L[$i][$j] == $L[$i + 1][$j + 1] + 1) {
            push @match, [ $i, $j ];
            ++$i;
            ++$j;
        } elsif ($L[$i + 1][$j] >= $L[$i][$j + 1]) {
            ++$i;
        } else {
            ++$j;
        }
    }

    # between two kept words, the old words not kept and the new ones pair up in order: a new word replaces an old one; the rest of
    # the old ones are removed, the rest of the new ones are inserted
    my (%kept, %replaces, @removed);
    my ($oi, $nj) = (0, 0);
    for my $mt (@match, [ $n, $m ]) {
        my ($mi, $mj) = @$mt;
        my @dl = ($oi .. $mi - 1);
        my @nl = ($nj .. $mj - 1);
        for my $k (0 .. (@dl > @nl ? $#dl : $#nl)) {
            if ($k <= $#dl && $k <= $#nl) { $replaces{ $nl[$k] } = $dl[$k] }
            elsif ($k <= $#dl) { push @removed, $dl[$k] }
        }
        $kept{$mj} = $mi if $mj < $m;
        ($oi, $nj) = ($mi + 1, $mj + 1);
    }

    my @events = map { +{ kind => 'removed', word => $O[$_]{word} } } @removed;
    my @out;
    my $prev = $keep ? $old[$keep - 1]{word} : undef;
    for my $k (0 .. $m - 1) {
        if (defined $kept{$k}) {
            my $o = $O[ $kept{$k} ];
            push @out, $o;
            $prev = $o->{word};
            next;
        }
        my $rec = $N[$k];
        my $word = $self->{next_id}++;
        my %w = (%$rec, word => $word);
        if (defined $replaces{$k}) {
            push @events, { kind => 'word', word => $word, text => $rec->{text}, start_ms => $rec->{start_ms},
                            end_ms => $rec->{end_ms}, status => $rec->{status} eq 'final' ? 'final' : 'revised',
                            replaces => $O[ $replaces{$k} ]{word}, after => undef };
        } else {
            push @events, { kind => 'word', word => $word, text => $rec->{text}, start_ms => $rec->{start_ms},
                            end_ms => $rec->{end_ms}, status => $rec->{status}, replaces => undef, after => $prev };
        }
        push @out, \%w;
        $prev = $word;
    }
    $self->{list} = [ @old[0 .. $keep - 1], @out ];
    return @events;
}

package ROCm::Inference;

# chat_start($m, \@messages, \%options): chat one token per step on the current sequence. Options as chat's but
# on_delta / on_token. $c->step returns (\@deltas, $going): the reply's new pieces as [$text, $kind] (reasoning,
# content, tool_call) and whether it goes on; $c->result then returns ($content, $reason, $message) as chat does.
sub chat_start {
    my ($m, $messages, $opts) = @_;
    my %o = %{ $opts // {} };
    my %vars = %{ delete $o{vars} // {} };
    my $budget = delete $o{max_thinking_tokens};
    my ($loop_guard, $on_loop) = delete @o{qw(loop_guard on_loop)};
    my ($images, $vision) = delete @o{qw(images vision)};
    croak "ROCm::Inference::chat_start: no on_delta / on_token (step returns the deltas)"
        if exists $o{on_delta} || exists $o{on_token};
    my $text = chat_render($m, $messages, %vars);
    my $tags = reply_tags($m);
    my ($open, $close, $closing) = @{ $tags->{reasoning} };
    my $history = eval { chat_render($m, $messages, %vars, add_generation_prompt => 0) } // '';
    my $gen = index($text, $history) == 0 ? substr($text, length $history) : $text;
    my $deltas = [];
    # the loop guard's state ($gst->{loop}: the loop found) is kept apart from $c, as the deltas are
    my $gst = { guard => $loop_guard ? ROCm::Inference::LoopGuard->new : undef, on_loop => $on_loop, tokens => 0 };
    my $c = bless { m => $m, seq => seq_current($m), max => $o{max_new_tokens} // 256, budget => $budget,
                    closing => $closing // $close, thinking => 0, n => 0, deltas => $deltas, opts => { %o },
                    gst => $gst },
                  'ROCm::Inference::ChatStream';
    # (the closure holds the list, not $c: a cycle through $c would keep the chat, and its model, for good)
    $c->{split} = _reply_splitter(rindex($gen, $open) > rindex($gen, $close) ? 'reasoning' : 'content', sub {
        my ($t, $k) = @_;
        push @$deltas, [$t, $k];
        if ($gst->{guard} && !$gst->{loop} && (my $hit = $gst->{guard}->feed($t, $k))) {
            $gst->{loop} = { %$hit, tokens => $gst->{tokens} };
            $gst->{on_loop}->($gst->{loop}) if $gst->{on_loop};
        }
        return 0;
    }, $tags);
    my $ids = tokenize($m, $text);
    my %g = (reuse_prefix => 1, %o);
    if ($images && @$images) {
        # an image chat (as chat does): the images' features and M-RoPE positions are the sequence's overrides (they go
        # with the sequence), and the prompt's prefix is reused by the images' keys
        croak 'ROCm::Inference::chat_start: images need a vision model (vision => vision_load($mmproj))' unless $vision;
        $ids = tokenize($m, image_text($vision, $text)) if $vision->{kind} eq 'gemma3';
        $ids = image_prompt($m, $vision, $ids, $images, reuse => $g{reuse_prefix});
    }
    $c->{prompt_n} = @$ids;
    $c->{stream} = stream_begin($m, $ids, \%g);
    return $c;
}

# step_streams(@streams): one step of each stream (of different sequences) in one forward pass for all of them
# (batched decoding: each weight is read once for all); per stream [$token, $text, $going, $reason] as its step
sub step_streams {
    my @s = @_;
    return () unless @s;
    for (@s) { Carp::croak("ROCm::Inference::step_streams: a freed stream") unless $_->{p} }
    return map { [ $_->[1], $_->[2], $_->[0] > 0, $_->[3] ] } _stream_step_batch([ map { $_->{p} } @s ]);
}

# step_chats(@chats): one step of each chat (chat_start, different sequences) in one forward pass; per chat
# [\@deltas, $going] as its step
sub step_chats {
    my @c = @_;
    my @live = grep { !$_->{done} } @c;
    my %r;
    my @r = step_streams(map { $_->{stream} } @live);
    $r{ 0 + $live[$_] } = [ $live[$_]->_took(@{ $r[$_] }) ] for 0 .. $#live;
    return map { $r{ 0 + $_ } // [ [], 0 ] } @c;
}

package ROCm::Inference::Stream;

sub step {
    my ($s) = @_;
    Carp::croak("ROCm::Inference::Stream: step after free") unless $s->{p};
    my ($rc, $tok, $text, $why) = ROCm::Inference::_stream_step($s->{p});
    return ($tok, $text, $rc > 0, $why);
}

sub tokens { ROCm::Inference::_stream_tokens($_[0]{p}) }
sub seq    { ROCm::Inference::_stream_seq($_[0]{p}) }

# a chunked stream (prefill_chunk): the chunk of its prompt from its next step on. True when set; false for a freed stream or
# one begun without chunks
sub set_prefill_chunk {
    my ($s, $n) = @_;
    return 0 unless $s->{p};
    return ROCm::Inference::_stream_set_prefill_chunk($s->{p}, $n) == 0 ? 1 : 0;
}

# the last token's log-probabilities after a step (with the logprobs option): { token, logprob, top => [[id, logprob]...] }
sub last_logprobs { ROCm::Inference::_stream_last_logprobs($_[0]{p}) }

sub free {
    my ($s) = @_;
    ROCm::Inference::_stream_free($s->{p}) if $s->{p};
    $s->{p} = undef;
}

sub DESTROY { $_[0]->free }

package ROCm::Inference::ChatStream;

sub step {
    my ($c) = @_;
    return ([], 0) if $c->{done};
    return $c->_took($c->{stream}->step);
}

# What a step of the stream gave: the reply's deltas, and whether it goes on
sub _took {
    my ($c, $tok, $text, $going, $why) = @_;
    my $m = $c->{m};
    $c->{reason} = $why;
    ++$c->{n} if $tok >= 0;
    $c->{gst}{tokens} = $c->{n};
    $c->{split}{feed}->($text) if length $text;
    my $lp = $c->{gst}{loop};
    if ($going && $lp && $lp->{kind} eq 'reasoning' && !$c->{looped} && $c->{n} < $c->{max}) {
        # a loop in the reasoning: closed as an exhausted budget is, once; the answer goes on
        $c->{looped} = 1;
        $c->{gst}{loop} = undef;
        $c->{gst}{guard}->reset;
        $c->_close_reasoning;
    } elsif ($going && defined $c->{budget} && $tok >= 0 && $c->{split}{kind}->() eq 'reasoning' &&
        ++$c->{thinking} >= $c->{budget} && $c->{n} < $c->{max}) {
        # out of thinking budget: close the reasoning as the model would, right after the tokens so far
        $c->_close_reasoning;
        $c->{budget} = undef;
    } elsif ($lp && $going) {
        # a loop in the content or a tool call, or a second one in the reasoning: the reply ends (STOP_REPEAT)
        $c->{done} = 1;
        $c->{stream}->free;
        $c->{msg} = ROCm::Inference::_repeat_msg($c->{split}{finish}->(), $lp, $c->{looped});
        $c->{reason} = ROCm::Inference::STOP_REPEAT();
    } elsif (!$going) {
        $c->{done} = 1;
        $c->{stream}->free;
        $c->{msg} = $c->{split}{finish}->();
    }
    my @d = @{ $c->{deltas} };
    @{ $c->{deltas} } = ();
    return (\@d, !$c->{done});
}

# the reasoning closed right after the tokens so far (the budget's close, and the loop's): the closing tag, then the
# answer's stream from there
sub _close_reasoning {
    my ($c) = @_;
    my $m = $c->{m};
    $c->{stream}->free;
    ROCm::Inference::seq_select($m, $c->{seq});
    $c->{split}{feed}->($c->{closing});
    $c->{stream} = ROCm::Inference::stream_begin($m, ROCm::Inference::_text_ids($m, $c->{closing}),
                                                 { %{ $c->{opts} }, reuse_prefix => 0,
                                                   max_new_tokens => $c->{max} - $c->{n} });
    return;
}

sub seq { $_[0]{seq} }
sub tokens { $_[0]{n} }
sub prompt_tokens { $_[0]{prompt_n} }

sub result {
    my ($c) = @_;
    return unless $c->{done};
    return ($c->{msg}{content}, $c->{reason}, $c->{msg});
}

package ROCm::Inference;

package ROCm::Inference;

# speech_load($talker_gguf, $codec_gguf): the Qwen3-TTS pair (rocm-convert of the 0.6B Base checkpoint and of its speech
# tokenizer's decoder) as a ROCm::Inference::Speech object. $s->speak($text, voice => $v, language => 'english', ...)
# returns the samples (24 kHz float32, packed) and the talker's frame count; speech_wav16 turns them into a WAV file.
sub speech_load {
    my ($talker, $codec) = @_;
    return ROCm::Inference::Speech->new($talker, $codec);
}

# speech_voice($dir): a voice directory (tools/qwen3tts_voice.py): {ref_text, frames, codes (packed int32), spk (packed
# float32)}
sub speech_voice {
    my ($dir) = @_;
    my $js = do { local $/; open my $fh, '<', "$dir/voice.json" or die "$dir/voice.json: $!\n"; <$fh> };
    my $v = ROCm::Inference::json_decode($js);
    my $codes = do { local $/; open my $fh, '<:raw', "$dir/codes.i32" or die "$dir/codes.i32: $!\n"; <$fh> };
    my $spk = do { local $/; open my $fh, '<:raw', "$dir/spk.f32" or die "$dir/spk.f32: $!\n"; <$fh> };
    die "$dir: the voice's files do not match voice.json\n"
        unless length($codes) == $v->{frames} * $v->{codebooks} * 4 && length($spk) == $v->{n_embd} * 4;
    return { ref_text => $v->{ref_text}, frames => $v->{frames}, codes => $codes, spk => $spk };
}

# speech_voice_write($dir, $voice): the voice's directory (voice.json, codes.i32, spk.f32) as speech_voice reads it; the
# directory is created. Returns the directory's path.
sub speech_voice_write {
    my ($dir, $v) = @_;
    mkdir $dir or die "$dir: $!\n" unless -d $dir;
    my $write = sub {
        my ($path, $bytes) = @_;
        my $tmp = "$path.tmp$$";
        open my $fh, '>:raw', $tmp or die "$tmp: $!\n";
        print {$fh} $bytes or die "$tmp: $!\n";
        close $fh or die "$tmp: $!\n";
        rename $tmp, $path or die "$path: $!\n";
    };
    $write->("$dir/codes.i32", $v->{codes});
    $write->("$dir/spk.f32", $v->{spk});
    require JSON::PP;
    my $js = JSON::PP->new->canonical->utf8->encode({ref_text => $v->{ref_text}, frames => $v->{frames}, codebooks => 16,
                                                    n_embd => length($v->{spk}) / 4}) . "\n";
    $write->("$dir/voice.json", $js);
    return $dir;
}

# speech_wav_samples($wav_bytes, $rate): a WAV file's samples as mono float32 at $rate (packed; the band-limited resampler)
sub speech_wav_samples {
    my ($wav, $rate) = @_;
    return ROCm::Inference::_audio_wav_samples($wav, $rate // 24000);
}

# speech_wav16($samples, $rate): a mono 16-bit PCM WAV file's bytes of float32 samples (clipped to [-1, 1])
sub speech_wav16 {
    my ($samples, $rate) = @_;
    $rate //= 24000;
    my @f = unpack 'f<*', $samples;
    my $pcm = pack 's<*', map { my $v = $_ > 1 ? 1 : $_ < -1 ? -1 : $_; int(sprintf('%.0f', $v * 32767)) } @f;
    my $n = length $pcm;
    return pack('a4 V a4 a4 V v v V V v v a4 V', 'RIFF', 36 + $n, 'WAVE', 'fmt ', 16, 1, 1, $rate, $rate * 2, 2, 16,
                'data', $n) . $pcm;
}

# speech_flac16($samples, $rate): a FLAC stream (16-bit mono, lossless: the same samples as speech_wav16) of float32 samples
sub speech_flac16 {
    my ($samples, $rate) = @_;
    return ROCm::Inference::_audio_flac16($samples, $rate // 24000);
}

# sd_load($gguf): the image model (rocm-convert of a diffusers pipeline: sd-turbo) as a ROCm::Inference::Image object;
# $img->generate($prompt, size => '512x512', seed => 0) returns the PNG bytes (one step; on the host, about half a minute
# at 512 x 512). The seed fixes the latents (not torch's sequence).
sub sd_load {
    my ($path) = @_;
    return ROCm::Inference::Image->new($path);
}

package ROCm::Inference::Image;

sub new {
    my ($class, $path) = @_;
    my $h = ROCm::Inference::_sd_open($path);
    return bless { h => $h, path => $path }, $class;
}

# $img->job($prompt, size => 'WIDTHxHEIGHT', seed => N): a ROCm::Inference::Image::Job (the text stage has run; the one UNet step is next).
# sd-turbo has one step, so the steps are not an option here. The size: multiples of 8 from 64 to 1024 (512 x 512 by default).
sub job {
    my ($img, $prompt, %o) = @_;
    my ($w, $h) = (512, 512);
    if (defined $o{size}) {
        ($w, $h) = $o{size} =~ /\A(\d+)x(\d+)\z/ or die "size: WIDTHxHEIGHT, not '$o{size}'\n";
    }
    die "size: multiples of 8 between 64 and 1024\n"
        unless $w % 8 == 0 && $h % 8 == 0 && $w >= 64 && $h >= 64 && $w <= 1024 && $h <= 1024;
    my $handle = ROCm::Inference::_sd_gen_begin($img->{h}, $prompt, $o{seed} // 0, $w, $h);
    return ROCm::Inference::Image::Job->new(pipe => $img, handle => $handle, width => $w, height => $h);
}

# $img->generate($prompt, size => 'WIDTHxHEIGHT', seed => N): PNG bytes (512 x 512 by default)
sub generate {
    my ($img, $prompt, %o) = @_;
    my $job = $img->job($prompt, %o);
    $job->step while $job->done < $job->steps;
    return $job->png;
}

sub DESTROY {
    my ($img) = @_;
    ROCm::Inference::_sd_close($img->{h}) if $img->{h};
    $img->{h} = 0;
}

# an sd-turbo run by stages (Image->job), for the server's job driver: the job exists when the text stage has run (5%), step() is the
# one UNet step (90%), png() decodes once it has run (5%). The job holds its model, so the model stays open while the job lives.
package ROCm::Inference::Image::Job;

sub new {
    my ($class, %o) = @_;
    return bless { finished => 0, %o }, $class;
}

sub steps {
    my ($job) = @_;
    return ROCm::Inference::_sd_gen_steps($job->{handle});
}

sub done {
    my ($job) = @_;
    return ROCm::Inference::_sd_gen_done($job->{handle});
}

# runs the next step; returns the steps run so far
sub step {
    my ($job) = @_;
    die "sd job: every step has run\n" if $job->done >= $job->steps;
    ROCm::Inference::_sd_gen_step($job->{handle});
    return $job->done;
}

# the image as PNG bytes, once the step has run
sub png {
    my ($job) = @_;
    die "sd job: the steps have not all run\n" if $job->done < $job->steps;
    die "sd job: the image is taken already\n" if $job->{finished};
    my $png = ROCm::Inference::_sd_gen_finish_png($job->{handle}, $job->{width}, $job->{height});
    $job->{finished} = 1;
    return $png;
}

# the run's percent for a progress display: the text stage is done when the job exists (5), the step takes 5 to 95, the decode 95 to 100
sub percent {
    my ($job) = @_;
    return 100 if $job->{finished};
    return 5 + 90 * $job->done / $job->steps;
}

sub DESTROY {
    my ($job) = @_;
    return unless $job->{handle};
    ROCm::Inference::_sd_gen_free($job->{handle});
    $job->{handle} = 0;
}

# MiniMax-H3-Image (text to image): the four GGUFs of a directory (text-encoder-bf16.gguf, dit-bf16.gguf, pdd-heads.gguf,
# vae-decoder-f32.gguf: rocm-convert of /hf/MiniMax-H3-Image). The released pipeline generates on a canvas of at least 2048 x 2048
# and resizes to the request; a request is WIDTH x HEIGHT, multiples of 32 from 256 to 2048.
package ROCm::Inference::MiniMaxImage;

sub new {
    my ($class, $dir) = @_;
    my %f = map { $_ => "$dir/$_" } qw(text-encoder-bf16.gguf dit-bf16.gguf pdd-heads.gguf vae-decoder-f32.gguf);
    for my $file (values %f) { die "minimax: no file $file\n" unless -f $file }
    my $h = ROCm::Inference::_mm_open(@f{qw(text-encoder-bf16.gguf dit-bf16.gguf pdd-heads.gguf vae-decoder-f32.gguf)});
    return bless { h => $h, dir => $dir }, $class;
}

# release(): the DiT closed (its memory given back); the next image opens it again
sub release { ROCm::Inference::_mm_release($_[0]{h}) }

# start($prompt, size => 'WxH', seed => n, fast => 0|1): the image on its own thread, a job (poll, png, cancel, logs, error); the
# caller's loop serves meanwhile (the image's phases and steps come as logs: $job->logs). fast (default 0, the exact path): the fast linears
# (hipBLASLt, BF16 output: about twice as fast, the image a little different from fast => 0)
sub start {
    my ($img, $prompt, %o) = @_;
    my ($w, $h) = split /x/, $o{size} // '1024x1024';
    my $g = ROCm::Inference::_mm_gen_start($img->{h}, $prompt, $h, $w, $o{seed} // 0, $o{fast} // 0);
    die "MiniMax-H3-Image: the job did not start (the sizes: multiples of 32)\n" unless $g;  # (a null handle would crash the poll)
    return bless { g => $g, w => $w, h => $h }, 'ROCm::Inference::MiniMaxJob';
}

# $img->job($prompt, size => 'WxH', seed => n, fast => 0|1): a ROCm::Inference::MiniMaxImage::Run (the image on its own thread, by stages
# as the server's job driver polls it); the sizes: multiples of 32 from 256 to 2048 (1024 x 1024 by default)
sub job {
    my ($img, $prompt, %o) = @_;
    my ($w, $h) = (1024, 1024);
    if (defined $o{size}) {
        ($w, $h) = $o{size} =~ /\A(\d+)x(\d+)\z/ or die "size: WIDTHxHEIGHT, not '$o{size}'\n";
    }
    die "size: multiples of 32 between 256 and 2048\n"
        unless $w % 32 == 0 && $h % 32 == 0 && $w >= 256 && $h >= 256 && $w <= 2048 && $h <= 2048;
    return ROCm::Inference::MiniMaxImage::Run->new(job => $img->start($prompt, size => "${w}x$h", seed => $o{seed} // 0, fast => $o{fast} // 0));
}

package ROCm::Inference::MiniMaxJob;

sub poll   { ROCm::Inference::_mm_gen_poll($_[0]{g}) }    # 0 running, 1 done, -1 failed, -2 cancelled
sub png    { my ($j) = @_; ROCm::Inference::_mm_gen_png($j->{g}, $j->{w}, $j->{h}) }
sub cancel { ROCm::Inference::_mm_gen_cancel($_[0]{g}) }
sub error  { ROCm::Inference::_mm_gen_error($_[0]{g}) }
sub logs {  # the lines written since the last call: ([event, message], ...)
    my ($j) = @_;
    my @l = ROCm::Inference::_mm_gen_logs($j->{g});
    my @p;
    push @p, [ splice(@l, 0, 2) ] while @l;
    return @p;
}
sub DESTROY {  # the job is cancelled and joined when it is dropped (a client left, or the server stops)
    my ($j) = @_;
    ROCm::Inference::_mm_gen_free($j->{g}) if $j->{g};
    $j->{g} = 0;
}

# A MiniMax-H3-Image run by stages (MiniMaxImage->job). The image is made on the job's thread, so the run has no stages of its own: step()
# is the poll (a run past 30 minutes is cancelled), done() is true once the thread has ended, png() is the image (it dies when the run
# failed or was cancelled), logs() the pipeline's lines since the last call. percent() is 5 while it runs and 95 once it has ended.
# Freeing the run frees the job, which cancels and joins the thread when it still runs.
package ROCm::Inference::MiniMaxImage::Run;

use Time::HiRes ();

sub new {
    my ($class, %o) = @_;
    return bless { t0 => Time::HiRes::time(), timed_out => 0, %o }, $class;
}

sub steps { 1 }

sub done {
    my ($run) = @_;
    return $run->{job}->poll ? 1 : 0;  # poll: 0 running, 1 done, -1 failed, -2 cancelled
}

sub step {
    my ($run) = @_;
    if (!$run->done && Time::HiRes::time() - $run->{t0} > 1800) {
        $run->{timed_out} = 1;
        $run->{job}->cancel;
    }
    return $run->done;
}

sub png {
    my ($run) = @_;
    die "the image is not made yet" unless $run->done;
    die "no end after 30 minutes: cancelled" if $run->{timed_out};
    my $st = $run->{job}->poll;
    die "cancelled" if $st == -2;
    if ($st == -1) {
        (my $why = $run->{job}->error) =~ s/\s+\z//;
        die(length $why ? "$why" : "no image");
    }
    return $run->{job}->png;
}

sub percent {
    my ($run) = @_;
    return $run->done ? 95 : 5;
}

sub logs { $_[0]{job}->logs }

package ROCm::Inference::MiniMaxImage;

# The canvas the released pipeline generates a request on (get_image_canvas_size): scaled up to 2048 x 2048 pixels at the
# same aspect ratio, each side rounded to a multiple of 32 (the engine's canvas_size; the result is resized back).
sub canvas {
    my ($w, $h) = @_;
    my $scale = 1;
    $scale = sqrt(2048 * 2048 / ($w * $h)) if $w * $h < 2048 * 2048;
    my $r = sub { my $v = POSIX::lrint($_[0] / 32) * 32; $v < 32 ? 32 : $v };  # (round half to even, as nearbyint)
    return ($r->($w * $scale), $r->($h * $scale));
}

sub generate {
    my ($img, $prompt, %o) = @_;
    my ($w, $h) = (1024, 1024);
    if (defined $o{size}) {
        ($w, $h) = $o{size} =~ /\A(\d+)x(\d+)\z/ or die "size: WIDTHxHEIGHT, not '$o{size}'\n";
    }
    die "size: multiples of 32 between 256 and 2048\n"
        unless $w % 32 == 0 && $h % 32 == 0 && $w >= 256 && $h >= 256 && $w <= 2048 && $h <= 2048;
    return ROCm::Inference::_mm_generate_png($img->{h}, $prompt, $o{seed} // 0, $w, $h, $o{fast} // 0);
}

sub DESTROY {
    my ($img) = @_;
    ROCm::Inference::_mm_close($img->{h}) if $img->{h};
    $img->{h} = 0;
}

# AudioLDM 2 (text to audio, the model directory of diffusers' AudioLDM2Pipeline: text_encoder/, text_encoder_2/, projection_model/,
# language_model/, unet/, vae/, vocoder/, and the tokenizers tokenizer/ (RoBERTa, the CLAP's) and tokenizer_2/ (T5's) with their
# tokenizer.json files). The pipeline is engine code (src/audioldm2_pipeline.h); the tokenizers are read here.
package ROCm::Inference::AudioLDM2;
use JSON::PP ();

sub _json {
    my ($file) = @_;
    open my $fh, '<:raw', $file or die "audioldm2: $file: $!\n";
    local $/;
    my $raw = <$fh>;
    return JSON::PP->new->utf8->decode($raw);
}

sub new {
    my ($class, $dir) = @_;
    die "audioldm2: $dir is not a directory\n" unless -d $dir;
    my $clap = _json("$dir/tokenizer/tokenizer.json");
    my $t5 = _json("$dir/tokenizer_2/tokenizer.json");
    my %id = %{ $clap->{model}{vocab} };
    my @vocab;
    $vocab[$id{$_}] = $_ for keys %id;
    die "audioldm2: the CLAP vocabulary has gaps\n" if grep { !defined } @vocab;
    my @merges = map { ref $_ ? join(' ', @$_) : $_ } @{ $clap->{model}{merges} };
    my @pieces = map { $_->[0] } @{ $t5->{model}{vocab} };
    my @scores = map { $_->[1] + 0 } @{ $t5->{model}{vocab} };
    my $h = ROCm::Inference::_aud_open($dir, \@vocab, \@merges, \@pieces, \@scores);
    return bless { h => $h, dir => $dir }, $class;
}

# generate($prompt, seconds => 5, steps => 100, guidance => 3.5, seed => 0, negative => ''): a mono 16-bit WAV (16 kHz) of the audio
# $aud->job($prompt, seconds => 5, steps => 100, guidance => 3.5, seed => 0, negative => ''): a ROCm::Inference::AudioLDM2::Job (the text
# stage has run; the initial latent is the seed's). The server's audio jobs run it one sampler step a round.
sub job {
    my ($self, $prompt, %o) = @_;
    die "audioldm2: the prompt is required\n" unless defined $prompt && length $prompt;
    my $seconds = $o{seconds} // 5;
    my $steps = $o{steps} // 100;
    my $guidance = $o{guidance} // 3.5;
    my $seed = $o{seed} // 0;
    my $negative = $o{negative} // '';
    my $handle = ROCm::Inference::_aud_gen_begin($self->{h}, $prompt, $negative, $seconds, $steps, $guidance, $seed);
    return ROCm::Inference::AudioLDM2::Job->new(pipe => $self, handle => $handle, steps => $steps);
}

# generate($prompt, seconds => 5, steps => 100, guidance => 3.5, seed => 0, negative => ''): a mono 16-bit WAV (16 kHz) of the audio,
# the job's steps run in turn
sub generate {
    my ($self, $prompt, %o) = @_;
    my $job = $self->job($prompt, %o);
    $job->step while $job->done < $job->steps;
    return $job->wav;
}

sub DESTROY {
    my ($self) = @_;
    ROCm::Inference::_aud_close($self->{h}) if $self->{h};
    $self->{h} = 0;
}

# an AudioLDM 2 clip by stages (AudioLDM2->job, for a caller that reports progress between the steps: the server's audio jobs): step()
# is one sampler step, wav() the WAV file once every step has run (its decode, the last 5%). The job holds its pipeline, so the pipeline
# stays open while the job lives.
package ROCm::Inference::AudioLDM2::Job;

sub new {
    my ($class, %o) = @_;
    return bless { %o }, $class;
}

sub steps {
    my ($job) = @_;
    return $job->{steps};
}

sub done {
    my ($job) = @_;
    return ROCm::Inference::_aud_gen_done($job->{handle});
}

# runs the next sampler step; returns the steps run so far
sub step {
    my ($job) = @_;
    die "audioldm2 job: every step has run\n" if $job->done >= $job->steps;
    ROCm::Inference::_aud_gen_step($job->{handle});
    return $job->done;
}

# the run's percent for a progress display: the text stage is done when the job exists (5), the steps take 5 to 95, the decode 95 to 100
sub percent {
    my ($job) = @_;
    return 100 if defined $job->{wav};
    return 5 + 90 * $job->done / $job->steps;
}

# the WAV file's bytes (mono, 16 kHz, 16 bit) once every step has run: the decode runs here, once
sub wav {
    my ($job) = @_;
    die "audioldm2 job: the steps have not all run\n" if $job->done < $job->steps;
    $job->{wav} //= ROCm::Inference::speech_wav16(ROCm::Inference::_aud_gen_finish($job->{handle}), 16000);
    return $job->{wav};
}

sub DESTROY {
    my ($job) = @_;
    ROCm::Inference::_aud_gen_free($job->{handle}) if $job->{handle};
    $job->{handle} = 0;
}

1;

# Z-Image-Turbo (text to image, 256 x 256 for now): the ComfyUI files of a directory in ComfyUI's layout
# (diffusion_models/z_image_turbo_bf16.safetensors, vae/ae.safetensors, text_encoders/qwen_3_4b.safetensors), read in place,
# and the Qwen3 tokenizer.json beside the text encoder (text_encoders/tokenizer.json: ComfyUI ships none; take it from the
# Hugging Face Qwen3-4B repository). The pipeline is engine code (src/zimage_pipe.h); the prompt's chat template is its own.
package ROCm::Inference::ZImage;

sub new {
    my ($class, $dir, %o) = @_;
    my %f = (dit => "$dir/diffusion_models/z_image_turbo_bf16.safetensors", vae => "$dir/vae/ae.safetensors",
             te => "$dir/text_encoders/qwen_3_4b.safetensors", tokenizer => $o{tokenizer} // "$dir/text_encoders/tokenizer.json");
    for my $file (values %f) { die "zimage: no file $file\n" unless -f $file }
    my ($vocab, $merges) = _tokenizer($f{tokenizer});
    my $h = ROCm::Inference::_zi_open(@f{qw(dit vae te)}, $vocab, $merges);
    return bless { h => $h, dir => $dir }, $class;
}

# the vocabulary by id (the added tokens by their content, a gap as [PADn]) and the merges as "a b" strings, from tokenizer.json
sub _tokenizer {
    my ($file) = @_;
    open my $fh, '<:raw', $file or die "zimage: $file: $!\n";
    my $tj = ROCm::Inference::json_decode(do { local $/; <$fh> });
    my %id2tok = reverse %{ $tj->{model}{vocab} };
    my %added = map { $_->{id} => $_->{content} } @{ $tj->{added_tokens} || [] };
    my $n = 0;
    $n = $_ + 1 for (keys %id2tok, keys %added);
    my @vocab = map { $added{$_} // $id2tok{$_} // "[PAD$_]" } 0 .. $n - 1;
    my @merges = map { ref $_ ? join(' ', @$_) : $_ } @{ $tj->{model}{merges} };
    return (\@vocab, \@merges);
}

# $img->job($prompt, size => 'WIDTHxHEIGHT', seed => N, steps => N): a ROCm::Inference::ZImage::Job (the text stage has run; the start
# noise is the seed's). The size: multiples of 16 from 64 to 1024 (1024 x 1024 by default); the steps: 1 to 50 (9 by default: the ComfyUI
# workflow the engine matches). The seed: torch's randn for the seed (ComfyUI's noise).
sub job {
    my ($img, $prompt, %o) = @_;
    my ($w, $h) = (1024, 1024);
    if (defined $o{size}) {
        ($w, $h) = $o{size} =~ /\A(\d+)x(\d+)\z/ or die "size: WIDTHxHEIGHT, not '$o{size}'\n";
    }
    die "size: multiples of 16 from 64 to 1024, not ${w}x$h\n"
        unless $w >= 64 && $h >= 64 && $w <= 1024 && $h <= 1024 && $w % 16 == 0 && $h % 16 == 0;
    my $steps = $o{steps} // 9;
    die "steps: 1 to 50, not '$steps'\n" unless $steps =~ /\A\d+\z/ && $steps >= 1 && $steps <= 50;
    my $handle = ROCm::Inference::_zi_gen_begin($img->{h}, $prompt, $o{seed} // 0, $w, $h, $steps);
    return ROCm::Inference::ZImage::Job->new(pipe => $img, handle => $handle, width => $w, height => $h);
}

# $img->generate($prompt, size => 'WIDTHxHEIGHT', seed => N, steps => N): PNG bytes (1024 x 1024 and nine steps by default)
sub generate {
    my ($img, $prompt, %o) = @_;
    my $job = $img->job($prompt, %o);
    $job->step while $job->done < $job->steps;
    return $job->png;
}

sub DESTROY {
    my ($img) = @_;
    ROCm::Inference::_zi_close($img->{h}) if $img->{h};
    $img->{h} = 0;
}

# a Z-Image-Turbo run by stages (ZImage->job), for a caller that reports progress between the steps (the server's job driver): the job
# exists when the text stage has run (5%), each step() is one sampler step (the steps share 90%), png() decodes once every step has run
# (5%). The job holds its pipeline, so the pipeline stays open while the job lives.
package ROCm::Inference::ZImage::Job;

sub new {
    my ($class, %o) = @_;
    return bless { finished => 0, %o }, $class;
}

sub steps {
    my ($job) = @_;
    return ROCm::Inference::_zi_gen_steps($job->{handle});
}

sub done {
    my ($job) = @_;
    return ROCm::Inference::_zi_gen_done($job->{handle});
}

# runs the next sampler step; returns the steps run so far
sub step {
    my ($job) = @_;
    die "zimage job: every step has run\n" if $job->done >= $job->steps;
    ROCm::Inference::_zi_gen_step($job->{handle});
    return $job->done;
}

# the run in pieces, for a caller that shares the device: about $ms milliseconds of it (at least one block of the next sampler step,
# or once every step has run one stage of the decode); true when the image is decoded (png then only writes it). The pieces give the
# image of step and png exactly
sub part {
    my ($job, $ms) = @_;
    die "zimage job: the image is taken already\n" if $job->{finished};
    return ROCm::Inference::_zi_gen_part($job->{handle}, $ms);
}

# the steps done, with the part of the one begun, then the decode's part: from 0 to steps + 1
sub progress {
    my ($job) = @_;
    return ROCm::Inference::_zi_gen_progress($job->{handle});
}

# the image as PNG bytes, once every step has run (the decode runs here, or its rest when part began it)
sub png {
    my ($job) = @_;
    die "zimage job: the steps have not all run\n" if $job->done < $job->steps;
    die "zimage job: the image is taken already\n" if $job->{finished};
    my $png = ROCm::Inference::_zi_gen_finish_png($job->{handle}, $job->{width}, $job->{height});
    $job->{finished} = 1;
    return $png;
}

# the run's percent for a progress display: 5 when the job exists, the steps take 5 to 95 (the first one's with the encoders), the
# decode 95 to 100 (a step or the decode begun by part counts its part)
sub percent {
    my ($job) = @_;
    return 100 if $job->{finished};
    my ($at, $n) = ($job->progress, $job->steps);
    return $at <= $n ? 5 + 90 * $at / $n : 95 + 5 * ($at - $n);
}

sub DESTROY {
    my ($job) = @_;
    return unless $job->{handle};
    ROCm::Inference::_zi_gen_free($job->{handle});
    $job->{handle} = 0;
}

# Qwen-Image 2.1 (text to image, RGBA PNG) from a ComfyUI models directory, read in place: the diffusion model
# (diffusion_models/qwen_image_2.1_bf16.safetensors, else qwen_image_2.1_int8_convrot.safetensors: the BF16 one runs about ten times
# faster on the device), the text encoder (text_encoders/qwen3vl_8b_int8_convrot.safetensors), the VAE
# (vae/qwen_image_2.1_vae_bf16.safetensors) and the Qwen tokenizer.json beside the text encoders (text_encoders/tokenizer.json, the one
# Z-Image reads). The pipeline is engine code (src/qwenimage21_pipe.h); an image is made on a background thread, one at a time, so the
# caller polls it.
# The FLUX.2 text encoder: a Qwen3 file, or a sharded set's index (model.safetensors.index.json), registered for the device once. The
# pipelines that use it hold it, so it is released when the last of them is gone; two klein 9B pipelines share one (Qwen3-8B).
package ROCm::Inference::Flux2::Text;

sub new {
    my ($class, $file) = @_;
    die "flux2: no file $file\n" unless -f $file;
    my $h = ROCm::Inference::_f2_text_open($file);
    return bless { h => $h, file => $file }, $class;
}

sub DESTROY {
    my ($text) = @_;
    ROCm::Inference::_f2_text_close($text->{h}) if $text->{h};
    $text->{h} = 0;
}

# FLUX.2 klein 4B (text to image; four steps, no guidance; --flux2 DIR): the directory holds transformer.safetensors (the klein
# repository's transformer), vae.safetensors (flux2-vae.safetensors), text_encoder.safetensors (Qwen3-4B: the ComfyUI file) and
# tokenizer/tokenizer.json (the klein repository's). The files are read in place; the pipeline is engine code (src/flux2_api.h).
package ROCm::Inference::Flux2;

sub new {
    my ($class, $dir) = @_;
    my %f = (dit => "$dir/transformer.safetensors", vae => "$dir/vae.safetensors", te => "$dir/text_encoder.safetensors",
             tokenizer => "$dir/tokenizer/tokenizer.json");
    for my $file (values %f) { die "flux2: no file $file\n" unless -f $file }
    my ($vocab, $merges) = ROCm::Inference::ZImage::_tokenizer($f{tokenizer});
    my $text = ROCm::Inference::Flux2::Text->new($f{te});
    my $h = ROCm::Inference::_f2_open($f{dit}, $f{vae}, $text->{h}, $vocab, $merges, 0);
    return bless { h => $h, dir => $dir, text => $text }, $class;
}

# FLUX.2 klein 9B (text to image; four steps, no guidance; BFL layout): transformer => FILE (the NVFP4 or the BF16 checkpoint), vae =>
# FILE (flux2-vae.safetensors), text => a ROCm::Inference::Flux2::Text (Qwen3-8B, shared with the other 9B pipeline), tokenizer =>
# FILE (the Qwen3 tokenizer.json), window => 1 to go on when the whole transformer cannot be registered (the BF16 checkpoint: its
# tensors are registered block by block). The files are read in place.
sub klein9b {
    my ($class, %o) = @_;
    for my $k (qw(transformer vae text tokenizer)) { die "flux2 klein 9B: no $k\n" unless $o{$k} }
    for my $file (@o{qw(transformer vae tokenizer)}) { die "flux2 klein 9B: no file $file\n" unless -f $file }
    my ($vocab, $merges) = ROCm::Inference::ZImage::_tokenizer($o{tokenizer});
    my $h = ROCm::Inference::_f2_open($o{transformer}, $o{vae}, $o{text}{h}, $vocab, $merges, $o{window} ? 1 : 0);
    return bless { h => $h, dir => $o{transformer}, text => $o{text} }, $class;
}

# $img->job($prompt, size => 'WIDTHxHEIGHT', seed => N, steps => N): a ROCm::Inference::Flux2::Job (the text stage has run; see Job)
sub job {
    my ($img, $prompt, %o) = @_;
    my ($w, $h) = (1024, 1024);
    if (defined $o{size}) {
        ($w, $h) = $o{size} =~ /\A(\d+)x(\d+)\z/ or die "size: WIDTHxHEIGHT, not '$o{size}'\n";
    }
    die "size: multiples of 16 from 64 to 1024, not ${w}x$h\n"
        unless $w >= 64 && $h >= 64 && $w <= 1024 && $h <= 1024 && $w % 16 == 0 && $h % 16 == 0;
    my $steps = $o{steps} // 4;
    die "steps: 1 to 50, not '$steps'\n" unless $steps =~ /\A\d+\z/ && $steps >= 1 && $steps <= 50;
    my $handle = ROCm::Inference::_f2_job_begin($img->{h}, $prompt, $o{seed} // 0, $w, $h, $steps);
    return ROCm::Inference::Flux2::Job->new(pipe => $img, handle => $handle, dev => 0, width => $w, height => $h);
}

# $img->edit_job($prompt, picture => BYTES, size => 'WIDTHxHEIGHT', seed => N, steps => N): a ROCm::Inference::Flux2::Job that edits a
# picture (PNG, JPEG, GIF or WebP bytes), as diffusers' Flux2KleinPipeline does with an image (klein 4B, the 9B NVFP4 pipeline and the
# BF16 9B pipeline, all three checked against the float32 oracle: the BF16 one with its two-part products). Without size the output is the picture's own edit size (its shape at most 1024 x 1024 pixels); with size it keeps the picture's
# shape at that many pixels (each side a multiple of 16 from 64 to 1024). The job's width and height are the output's.
sub edit_job {
    my ($img, $prompt, %o) = @_;
    die "edit: no picture\n" unless defined $o{picture} && length $o{picture};
    my ($w, $h) = (0, 0);
    if (defined $o{size}) {
        ($w, $h) = $o{size} =~ /\A(\d+)x(\d+)\z/ or die "size: WIDTHxHEIGHT, not '$o{size}'\n";
        die "size: multiples of 16 from 64 to 1024, not ${w}x$h\n"
            unless $w >= 64 && $h >= 64 && $w <= 1024 && $h <= 1024 && $w % 16 == 0 && $h % 16 == 0;
    }
    my $steps = $o{steps} // 4;
    die "steps: 1 to 50, not '$steps'\n" unless $steps =~ /\A\d+\z/ && $steps >= 1 && $steps <= 50;
    my ($handle, $ow, $oh) = ROCm::Inference::_f2_job_begin_edit($img->{h}, $prompt, $o{picture}, $o{seed} // 0, $w, $h, $steps);
    return ROCm::Inference::Flux2::Job->new(pipe => $img, handle => $handle, dev => 0, width => $ow, height => $oh);
}

# $img->generate($prompt, size => 'WIDTHxHEIGHT', seed => N, steps => N): PNG bytes (1024 x 1024 and four steps by default)
sub generate {
    my ($img, $prompt, %o) = @_;
    my $job = $img->job($prompt, %o);
    $job->step while $job->done < $job->steps;
    return $job->png;
}

sub DESTROY {
    my ($img) = @_;
    ROCm::Inference::_f2_close($img->{h}) if $img->{h};
    $img->{h} = 0;
}

# FLUX.2 dev (text to image; FP8 transformer with its guidance embedding; 28 steps and guidance 4 by default): transformer => FILE
# (flux2_dev_fp8mixed.safetensors), vae => FILE (flux2-vae.safetensors), text => FILE (Mistral-Small-3.1's safetensors, BF16) and
# tokenizer => FILE (its tokenizer.json). The three files are registered whole when the pipeline opens (src/flux2_dev_api.h).
package ROCm::Inference::Flux2::Dev;

# loras => { NAME => { file => FILE, recipe => 'turbo' | 'plain' } }: the LoRAs the server has (name => file and the recipe a request
# with "lora": NAME runs on: 'turbo' is the Turbo recipe, 8 steps, guidance 2.5, fal's sigmas; 'plain' is the default schedule with the
# request's steps and guidance). One LoRA is loaded at a time: a job with another name swaps it in (no job may run meanwhile).
# the arguments' checks (the files, the LoRAs): the LoRAs, as a hash
sub _check {
    my (%o) = @_;
    for my $k (qw(transformer vae text tokenizer)) { die "flux2 dev: no $k\n" unless $o{$k} }
    for my $file (@o{qw(transformer vae text tokenizer)}) { die "flux2 dev: no file $file\n" unless -f $file }
    my %loras = %{ $o{loras} // {} };
    for my $name (keys %loras) {
        my $l = $loras{$name};
        die "flux2 dev: LoRA '$name' has no file\n" unless $l->{file} && -f $l->{file};
        die "flux2 dev: LoRA '$name' recipe is turbo or plain, not '$l->{recipe}'\n"
            unless ($l->{recipe} // '') =~ /\A(?:turbo|plain)\z/;
    }
    return %loras;
}

sub new {
    my ($class, %o) = @_;
    my %loras = _check(%o);
    my $h = ROCm::Inference::_f2dev_open(@o{qw(transformer vae text tokenizer)});
    return bless { h => $h, transformer => $o{transformer}, loras => \%loras, loaded => undef }, $class;
}

# ROCm::Inference::Flux2::Dev->begin(%o): the same as new, but the load runs on a thread of its own, so the caller goes on meanwhile.
# ready is true once the files are loaded; finish then gives the model (it dies when the load failed). progress is 0 to 1: the
# device's registered bytes that the load has added, against the transformer's, the text encoder's and the VAE's files (the three it
# registers whole).
sub begin {
    my ($class, %o) = @_;
    my %loras = _check(%o);
    my $task = ROCm::Inference::_f2dev_open_begin(@o{qw(transformer vae text tokenizer)});
    my $bytes = 0;
    $bytes += -s $o{$_} for qw(transformer vae);  # (the text encoder is registered by the text stage, not by the load)
    return bless { task => $task, base => ROCm::Inference::_f2dev_registered_bytes(), bytes => $bytes, transformer => $o{transformer},
                   loras => \%loras, loaded => undef }, $class;
}

sub ready { my ($img) = @_; return $img->{h} ? 1 : ROCm::Inference::_f2dev_open_poll($img->{task}) != 0 }

sub finish {
    my ($img) = @_;
    return $img if $img->{h};
    my $done = ROCm::Inference::_f2dev_open_poll($img->{task});
    die "flux2 dev: the load is not done\n" unless $done;
    $img->{h} = ROCm::Inference::_f2dev_open_take(delete $img->{task});  # (dies with the load's error when it failed)
    return $img;
}

sub progress {
    my ($img) = @_;
    return 1 if $img->{h} || !$img->{bytes};
    my $n = ROCm::Inference::_f2dev_registered_bytes() - $img->{base};
    my $f = $n <= 0 ? 0 : $n / $img->{bytes};  # (the last 1% is the tokenizer's: 99 until it is loaded)
    return $f > 0.99 ? 0.99 : $f;
}

# the names of the LoRAs (for the server's model list and the error messages)
sub lora_names { my ($img) = @_; return sort keys %{ $img->{loras} } }

# $img->job($prompt, size => 'WIDTHxHEIGHT', seed => N, steps => N, guidance => X, lora => NAME): a ROCm::Inference::Flux2::Job (the text
# stage has run). With lora => NAME the LoRA's recipe is used: a 'turbo' one takes no steps or guidance of the request's.
sub job {
    my ($img, $prompt, %o) = @_;
    my ($w, $h) = (1024, 1024);
    if (defined $o{size}) {
        ($w, $h) = $o{size} =~ /\A(\d+)x(\d+)\z/ or die "size: WIDTHxHEIGHT, not '$o{size}'\n";
    }
    die "size: multiples of 16 from 64 to 1024, not ${w}x$h\n"
        unless $w >= 64 && $h >= 64 && $w <= 1024 && $h <= 1024 && $w % 16 == 0 && $h % 16 == 0;
    my $lora = defined $o{lora} ? $img->{loras}{ $o{lora} } : undef;
    die "lora: no LoRA '$o{lora}' (this server has: ".join(', ', $img->lora_names).")\n"
        if defined $o{lora} && !$lora;
    if ($lora && $lora->{recipe} eq 'turbo') {
        die "lora '$o{lora}' (Turbo) takes 8 steps and guidance 2.5; leave steps and guidance out\n"
            if defined $o{steps} || defined $o{guidance};
        return $img->_start(2, $lora->{file}, $prompt, $o{seed} // 0, $w, $h, 8, 2.5);
    }
    my $steps = $o{steps} // 28;
    die "steps: 1 to 50, not '$steps'\n" unless $steps =~ /\A\d+\z/ && $steps >= 1 && $steps <= 50;
    my $guidance = $o{guidance} // 4;
    die "guidance: a number from 0 to 20, not '$guidance'\n" unless $guidance =~ /\A(?:\d+\.?\d*|\.\d+)\z/ && $guidance + 0 <= 20;
    return $img->_start($lora ? 1 : 0, $lora ? $lora->{file} : undef, $prompt, $o{seed} // 0, $w, $h, $steps, $guidance + 0);
}

# $img->edit_job($prompt, picture => BYTES, size => 'WIDTHxHEIGHT', seed => N, steps => N, guidance => X): a Flux2::Job that edits a
# picture (PNG, JPEG, GIF or WebP bytes), checked against the float32 oracle (tests/flux2_edit_verify). The output's size as klein's
# edit_job: the picture's own edit size, or its shape at the pixel budget size. 28 steps and guidance 4 by default; no LoRA. It starts
# on a thread, as job does. The picture's tokens are run at every step with the output's, so a step is slower than a plain one's
sub edit_job {
    my ($img, $prompt, %o) = @_;
    die "edit: no picture\n" unless defined $o{picture} && length $o{picture};
    die "edit: FLUX.2 dev edits without a LoRA\n" if defined $o{lora};
    my ($w, $h) = (0, 0);
    if (defined $o{size}) {
        ($w, $h) = $o{size} =~ /\A(\d+)x(\d+)\z/ or die "size: WIDTHxHEIGHT, not '$o{size}'\n";
        die "size: multiples of 16 from 64 to 1024, not ${w}x$h\n"
            unless $w >= 64 && $h >= 64 && $w <= 1024 && $h <= 1024 && $w % 16 == 0 && $h % 16 == 0;
    }
    my $steps = $o{steps} // 28;
    die "steps: 1 to 50, not '$steps'\n" unless $steps =~ /\A\d+\z/ && $steps >= 1 && $steps <= 50;
    my $guidance = $o{guidance} // 4;
    die "guidance: a number from 0 to 20, not '$guidance'\n" unless $guidance =~ /\A(?:\d+\.?\d*|\.\d+)\z/ && $guidance + 0 <= 20;
    my ($task, $ow, $oh) = ROCm::Inference::_f2dev_job_start_edit($img->{h}, $prompt, $o{picture}, $o{seed} // 0, $w, $h, $steps, $guidance + 0);
    return ROCm::Inference::Flux2::Job->new(pipe => $img, start => $task, nsteps => $steps, dev => 1, width => $ow, height => $oh);
}

# _start($recipe, $lora_file, $prompt, $seed, $w, $h, $steps, $guidance): the job, started on a thread (f2dev_job_start: the LoRA's load,
# a no-op when that file is loaded, then the text stage), so the server's loop answers other requests meanwhile. The Job is pending
# until the thread is done (Flux2::Job's starting); its first part, step or done takes it
sub _start {
    my ($img, $recipe, $file, $prompt, $seed, $w, $h, $steps, $guidance) = @_;
    my $task = ROCm::Inference::_f2dev_job_start($img->{h}, $recipe, $file, $prompt, $seed, $w, $h, $steps, $guidance);
    $img->{loaded} = $file if defined $file;  # (the LoRA the pipeline holds once the start has run; the engine skips a reload)
    return ROCm::Inference::Flux2::Job->new(pipe => $img, start => $task, nsteps => $steps, dev => 1, width => $w, height => $h);
}

# $img->generate($prompt, size => 'WIDTHxHEIGHT', seed => N, steps => N, guidance => X, lora => NAME): PNG bytes (1024 x 1024, 28 steps and
# guidance 4 by default; the sizes are multiples of 16 from 64 to 1024 here, the engine takes up to 2048)
sub generate {
    my ($img, $prompt, %o) = @_;
    my $job = $img->job($prompt, %o);
    $job->step while $job->done < $job->steps;
    return $job->png;
}

sub DESTROY {
    my ($img) = @_;
    # a load still running is waited for, and its model closed (its thread holds the device until it ends)
    $img->{h} = eval { ROCm::Inference::_f2dev_open_take(delete $img->{task}) } || 0 if $img->{task};
    ROCm::Inference::_f2dev_close($img->{h}) if $img->{h};
    $img->{h} = 0;
}

# a FLUX.2 run by stages (the job of either pipeline), for a caller that reports progress between the steps (the server's job driver):
# job() runs the text stage (5% of a run), each step() is one sampler step (the steps share 90%), png() decodes once every step has run
# (5%). The job holds its pipeline, so the pipeline stays open while the job lives.
package ROCm::Inference::Flux2::Job;

sub new {
    my ($class, %o) = @_;
    return bless { finished => 0, %o }, $class;
}

# a dev job started on a thread (Flux2::Dev's _start): true while its LoRA load and text stage run. $wait_ms: how long to wait for the
# thread here (0: no wait). Once the thread is done the job is taken (dies with the start's error when it failed)
sub starting {
    my ($job, $wait_ms) = @_;
    return 0 unless $job->{start};
    return 1 unless ROCm::Inference::_f2dev_start_poll($job->{start}, $wait_ms // 0);
    $job->{handle} = ROCm::Inference::_f2dev_start_take(delete $job->{start});  # (dies with the start's error)
    return 0;
}

# waits for a pending start (a caller that steps the job whole: generate)
sub _started {
    my ($job) = @_;
    return unless $job->{start};
    $job->{handle} = ROCm::Inference::_f2dev_start_take(delete $job->{start});
}

sub steps {
    my ($job) = @_;
    return $job->{nsteps} if $job->{start};
    return $job->{dev} ? ROCm::Inference::_f2dev_job_steps($job->{handle}) : ROCm::Inference::_f2_job_steps($job->{handle});
}

sub done {
    my ($job) = @_;
    return 0 if $job->{start};
    return $job->{dev} ? ROCm::Inference::_f2dev_job_done($job->{handle}) : ROCm::Inference::_f2_job_done($job->{handle});
}

# runs the next sampler step; returns the steps run so far
sub step {
    my ($job) = @_;
    $job->_started;
    die "flux2 job: every step has run\n" if $job->done >= $job->steps;
    if ($job->{dev}) { ROCm::Inference::_f2dev_job_step($job->{handle}) } else { ROCm::Inference::_f2_job_step($job->{handle}) }
    return $job->done;
}

# the run in pieces, for a caller that shares the device: about $ms milliseconds of it (at least one block of the next sampler step,
# or once every step has run one stage of the decode); true when the image is decoded (png then only writes it). The pieces give the
# image of step and png exactly
sub part {
    my ($job, $ms) = @_;
    die "flux2 job: the image is taken already\n" if $job->{finished};
    return 0 if $job->starting($ms > 20 ? 20 : $ms);  # (the start's thread: waited for briefly, so the loop does not spin)
    return $job->{dev} ? ROCm::Inference::_f2dev_job_part($job->{handle}, $ms) : ROCm::Inference::_f2_job_part($job->{handle}, $ms);
}

# the steps done, with the part of the one begun, then the decode's part: from 0 to steps + 1
sub progress {
    my ($job) = @_;
    return 0 if $job->{start};
    return $job->{dev} ? ROCm::Inference::_f2dev_job_progress($job->{handle}) : ROCm::Inference::_f2_job_progress($job->{handle});
}

# the image as PNG bytes, once every step has run (the decode runs here, or its rest when part began it)
sub png {
    my ($job) = @_;
    $job->_started;
    die "flux2 job: the steps have not all run\n" if $job->done < $job->steps;
    die "flux2 job: the image is taken already\n" if $job->{finished};
    my $png = $job->{dev}
        ? ROCm::Inference::_f2dev_job_finish_png($job->{handle}, $job->{width}, $job->{height})
        : ROCm::Inference::_f2_job_finish_png($job->{handle}, $job->{width}, $job->{height});
    $job->{finished} = 1;
    return $png;
}

# the run's percent for a progress display: the text stage is done when the job exists (5), the steps take 5 to 95, the decode 95 to
# 100 (a step or the decode begun by part counts its part)
sub percent {
    my ($job) = @_;
    return 100 if $job->{finished};
    return 0 if $job->{start};  # (the LoRA's load and the text stage: the first 5)
    my ($at, $n) = ($job->progress, $job->steps);
    return $at <= $n ? 5 + 90 * $at / $n : 95 + 5 * ($at - $n);
}

sub DESTROY {
    my ($job) = @_;
    # a start still running (a cancelled job): its thread is waited for here, then its job freed (the pipeline must outlive it)
    $job->{handle} = eval { ROCm::Inference::_f2dev_start_take(delete $job->{start}) } || 0 if $job->{start};
    return unless $job->{handle};
    if ($job->{dev}) { ROCm::Inference::_f2dev_job_free($job->{handle}) } else { ROCm::Inference::_f2_job_free($job->{handle}) }
    $job->{handle} = 0;
}

package ROCm::Inference::QwenImage21;

# the files of DIR: { dit, te, vae, tokenizer, bytes (the three models' sizes) }; dies when one is missing
sub files {
    my ($class, $dir, %o) = @_;
    my ($dit) = grep { -f } map { "$dir/diffusion_models/qwen_image_2.1_$_.safetensors" } qw(bf16 int8_convrot);
    my %f = (dit => $o{dit} // $dit, te => "$dir/text_encoders/qwen3vl_8b_int8_convrot.safetensors",
             vae => "$dir/vae/qwen_image_2.1_vae_bf16.safetensors", tokenizer => $o{tokenizer} // "$dir/text_encoders/tokenizer.json");
    die "qwen-image 2.1: no diffusion_models/qwen_image_2.1_bf16.safetensors (or _int8_convrot) in $dir\n" unless defined $f{dit};
    for my $k (qw(dit te vae tokenizer)) { die "qwen-image 2.1: no file $f{$k}\n" unless -f $f{$k} }
    $f{bytes} = 0;
    $f{bytes} += -s $f{$_} for qw(dit te vae);
    return \%f;
}

sub new {
    my ($class, $dir, %o) = @_;
    my $f = $class->files($dir, %o);
    my ($vocab, $merges) = ROCm::Inference::ZImage::_tokenizer($f->{tokenizer});
    my $h = ROCm::Inference::_qi21_open(@$f{qw(dit vae te)}, $vocab, $merges);
    return bless { h => $h, dir => $dir, files => $f }, $class;
}

# the size WIDTHxHEIGHT (multiples of 32 from 256 to 2048; 1024x1024 by default) as (width, height); dies on another
sub size {
    my ($class, $size) = @_;
    my ($w, $h) = (1024, 1024);
    if (defined $size) {
        ($w, $h) = $size =~ /\A(\d+)x(\d+)\z/ or die "size: WIDTHxHEIGHT, not '$size'\n";
    }
    die "size: multiples of 32 from 256 to 2048, not ${w}x$h\n"
        unless $w >= 256 && $h >= 256 && $w <= 2048 && $h <= 2048 && $w % 32 == 0 && $h % 32 == 0;
    return ($w, $h);
}

# $q->start($prompt, size => 'WIDTHxHEIGHT', steps => N, seed => N): 1 when the image is started, 0 when one is being made already.
# steps: 1 to 100 (the pipeline's 40); the seed draws torch's randn (diffusers' noise for the seed). Dies on a bad option.
sub start {
    my ($q, $prompt, %o) = @_;
    my ($w, $h) = ROCm::Inference::QwenImage21->size($o{size});
    my $steps = $o{steps} // 40;
    die "steps: 1 to 100, not '$steps'\n" unless $steps =~ /\A\d+\z/ && $steps >= 1 && $steps <= 100;
    my $seed = $o{seed} // 0;
    die "seed: a whole number, not '$seed'\n" unless $seed =~ /\A\d+\z/;
    return ROCm::Inference::_qi21_start($q->{h}, $prompt, $h, $w, $steps, $seed) == 0 ? 1 : 0;
}

# $q->start_edit($prompt, $image, resolution => N, steps => N, seed => N): an edit of the condition image (its file's bytes: PNG,
# JPEG, GIF, WebP): 1 when it is started, 0 when an image is being made already. resolution: the side of the pixel budget (256 to
# 2048, 1024 by default); the output keeps the image's aspect ratio (the pipeline's output_resolution). Dies on a bad option or an
# image it cannot read.
sub start_edit {
    my ($q, $prompt, $image, %o) = @_;
    my $res = $o{resolution} // 1024;
    die "resolution: 256 to 2048, not '$res'\n" unless $res =~ /\A\d+\z/ && $res >= 256 && $res <= 2048;
    my $steps = $o{steps} // 40;
    die "steps: 1 to 100, not '$steps'\n" unless $steps =~ /\A\d+\z/ && $steps >= 1 && $steps <= 100;
    my $seed = $o{seed} // 0;
    die "seed: a whole number, not '$seed'\n" unless $seed =~ /\A\d+\z/;
    die "image: the bytes of a picture\n" unless defined $image && length $image;
    return ROCm::Inference::_qi21_start_edit($q->{h}, $prompt, $image, $res, $steps, $seed) == 0 ? 1 : 0;
}

# the image: { status => running | done | failed | none, step, steps, seconds }
sub poll {
    my ($q) = @_;
    my ($st, $step, $steps, $secs) = ROCm::Inference::_qi21_poll($q->{h});
    my %name = (0 => 'running', 1 => 'done', -1 => 'failed', 2 => 'none');
    return { status => $name{$st} // 'none', step => $step, steps => $steps, seconds => $secs };
}

# the finished image's PNG bytes (the job is cleared); dies with the error of a failed one
sub take { my ($q) = @_; ROCm::Inference::_qi21_take($q->{h}) }

# asks the image being made to stop (it ends as failed with the error "cancelled", after its current step); 1 when one was being made
sub cancel { my ($q) = @_; ROCm::Inference::_qi21_cancel($q->{h}) }

# the whole image, waiting for it (scripts and tests; the server polls instead): PNG bytes
sub generate {
    my ($q, $prompt, %o) = @_;
    $q->start($prompt, %o) or die "qwen-image 2.1: an image is being made\n";
    select undef, undef, undef, 0.2 while $q->poll->{status} eq 'running';
    return $q->take;
}

# $q->job($prompt, size => ..., steps => ..., seed => ...): an image by stages on this thread (the server's image jobs, which share
# the device with the chats), the options as start's; with image => BYTES an edit of that picture, the options as start_edit's
# (resolution: the size's side, sqrt(width x height), when none is given). Only the host's part runs here (the prompt's tokens; an
# edit's picture decoded and resized); the encoders run as the first pieces of the first step. A ROCm::Inference::QwenImage21::Job;
# dies on a bad option or an image it cannot read.
sub job {
    my ($q, $prompt, %o) = @_;
    my $steps = $o{steps} // 40;
    die "steps: 1 to 100, not '$steps'\n" unless $steps =~ /\A\d+\z/ && $steps >= 1 && $steps <= 100;
    my $seed = $o{seed} // 0;
    die "seed: a whole number, not '$seed'\n" unless $seed =~ /\A\d+\z/;
    my ($w, $h) = ROCm::Inference::QwenImage21->size($o{size});
    my $handle;
    if (defined $o{image}) {
        die "image: the bytes of a picture\n" unless length $o{image};
        my $res = $o{resolution} // int(sqrt($w * $h) + 0.5);
        die "resolution: 256 to 2048, not '$res'\n" unless $res =~ /\A\d+\z/ && $res >= 256 && $res <= 2048;
        $handle = ROCm::Inference::_qi21_job_begin_edit($q->{h}, $prompt, $o{image}, $res, $steps, $seed);
        ($w, $h) = ROCm::Inference::_qi21_job_size($handle);
    }
    else {
        $handle = ROCm::Inference::_qi21_job_begin($q->{h}, $prompt, $w, $h, $steps, $seed);
    }
    return ROCm::Inference::QwenImage21::Job->new(handle => $handle, model => $q, width => $w, height => $h);
}

sub DESTROY {
    my ($q) = @_;
    ROCm::Inference::_qi21_close($q->{h}) if $q->{h};
    $q->{h} = 0;
}

# An image of Qwen-Image 2.1 by stages (QwenImage21->job): as the other image jobs (FLUX.2's, Z-Image's), the steps, a step, the run
# in pieces, the PNG. It holds its pipeline.
package ROCm::Inference::QwenImage21::Job;

sub new {
    my ($class, %o) = @_;
    return bless { finished => 0, %o }, $class;
}

sub steps { ROCm::Inference::_qi21_job_steps($_[0]{handle}) }

sub done { ROCm::Inference::_qi21_job_done($_[0]{handle}) }

# the output's size: (width, height) (an edit's follows its picture)
sub size { @{ $_[0] }{qw(width height)} }

# runs the next sampler step (the encoders and the prefix of the text and the condition first); returns the steps run so far
sub step {
    my ($job) = @_;
    die "qwen-image 2.1 job: every step has run\n" if $job->done >= $job->steps;
    ROCm::Inference::_qi21_job_step($job->{handle});
    return $job->done;
}

# the run in pieces, for a caller that shares the device: about $ms milliseconds of it (at least one layer or block of the
# encoders, one block of the prefix or of the next step, or once every step has run one stage of the decode); true when the image
# is decoded (png then only writes it). The pieces give the image of step and png exactly
sub part {
    my ($job, $ms) = @_;
    die "qwen-image 2.1 job: the image is taken already\n" if $job->{finished};
    return ROCm::Inference::_qi21_job_part($job->{handle}, $ms);
}

# the steps done, with the part of the one begun (the first step's includes the encoders and the prefix), then the decode's part:
# from 0 to steps + 1
sub progress { ROCm::Inference::_qi21_job_progress($_[0]{handle}) }

# the image as RGBA PNG bytes, once every step has run (the decode runs here, or its rest when part began it)
sub png {
    my ($job) = @_;
    die "qwen-image 2.1 job: the steps have not all run\n" if $job->done < $job->steps;
    die "qwen-image 2.1 job: the image is taken already\n" if $job->{finished};
    my $png = ROCm::Inference::_qi21_job_finish_png($job->{handle});
    $job->{finished} = 1;
    return $png;
}

# the run's percent for a progress display: the text stage is done when the job exists (5), the steps take 5 to 95, the decode 95 to
# 100 (a step or the decode begun by part counts its part)
sub percent {
    my ($job) = @_;
    return 100 if $job->{finished};
    my ($at, $n) = ($job->progress, $job->steps);
    return $at <= $n ? 5 + 90 * $at / $n : 95 + 5 * ($at - $n);
}

sub DESTROY {
    my ($job) = @_;
    return unless $job->{handle};
    ROCm::Inference::_qi21_job_free($job->{handle});
    $job->{handle} = 0;
}

package ROCm::Inference::QwenImage21;

package ROCm::Inference::QwenImage1;

# Qwen-Image (version 1), text to image (qwenimage1_pipe.h): the files of DIR, a ComfyUI models directory: diffusion_models/
# qwen_image_fp8_e4m3fn.safetensors, text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors (with text_encoders/tokenizer_qwen25vl.json,
# the Qwen2.5-VL tokenizer) and vae/qwen_image_vae.safetensors. Read in place; dies when one is missing.
sub files {
    my ($class, $dir, %o) = @_;
    my %f = (dit => $o{dit} // "$dir/diffusion_models/qwen_image_fp8_e4m3fn.safetensors",
             te => "$dir/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
             vae => "$dir/vae/qwen_image_vae.safetensors",
             tokenizer => $o{tokenizer} // "$dir/text_encoders/tokenizer_qwen25vl.json");
    for my $k (qw(dit te vae tokenizer)) { die "qwen-image 1: no file $f{$k}\n" unless -f $f{$k} }
    $f{bytes} = 0;
    $f{bytes} += -s $f{$_} for qw(dit te vae);
    return \%f;
}

sub new {
    my ($class, $dir, %o) = @_;
    my $f = $class->files($dir, %o);
    my ($vocab, $merges) = ROCm::Inference::ZImage::_tokenizer($f->{tokenizer});
    my $h = ROCm::Inference::_qi1_open(@$f{qw(dit vae te)}, $vocab, $merges);
    return bless { h => $h, dir => $dir, files => $f }, $class;
}

# the size WIDTHxHEIGHT (multiples of 16 from 256 to 2048; 1024x1024 by default) as (width, height); dies on another
sub size {
    my ($class, $size) = @_;
    my ($w, $h) = (1024, 1024);
    if (defined $size) {
        ($w, $h) = $size =~ /\A(\d+)x(\d+)\z/ or die "size: WIDTHxHEIGHT, not '$size'\n";
    }
    die "size: multiples of 16 from 256 to 2048, not ${w}x$h\n"
        unless $w >= 256 && $h >= 256 && $w <= 2048 && $h <= 2048 && $w % 16 == 0 && $h % 16 == 0;
    return ($w, $h);
}

# $q->start($prompt, size => 'WIDTHxHEIGHT', steps => N, cfg => X, negative => TEXT, seed => N): 1 when the image is started, 0 when
# one is being made already. steps: 1 to 100 (the default 20); cfg: the true CFG scale, 1 to 20 (4.0); negative: the negative prompt
# (undef: " "); the seed draws torch's randn (diffusers' noise for the seed). Dies on a bad option.
sub start {
    my ($q, $prompt, %o) = @_;
    my ($w, $h) = ROCm::Inference::QwenImage1->size($o{size});
    my $steps = $o{steps} // 20;
    die "steps: 1 to 100, not '$steps'\n" unless $steps =~ /\A\d+\z/ && $steps >= 1 && $steps <= 100;
    my $cfg = $o{cfg} // 4.0;
    die "cfg: 1 to 20, not '$cfg'\n" unless $cfg =~ /\A\d+(?:\.\d+)?\z/ && $cfg >= 1 && $cfg <= 20;
    my $seed = $o{seed} // 0;
    die "seed: a whole number, not '$seed'\n" unless $seed =~ /\A\d+\z/;
    return ROCm::Inference::_qi1_start($q->{h}, $prompt, $o{negative}, $h, $w, $steps, $cfg + 0, $seed) == 0 ? 1 : 0;
}

# the image: { status => running | done | failed | none, step, steps, seconds }
sub poll {
    my ($q) = @_;
    my ($st, $step, $steps, $secs) = ROCm::Inference::_qi1_poll($q->{h});
    my %name = (0 => 'running', 1 => 'done', -1 => 'failed', 2 => 'none');
    return { status => $name{$st} // 'none', step => $step, steps => $steps, seconds => $secs };
}

# the finished image's PNG bytes (the job is cleared); dies with the error of a failed one
sub take { my ($q) = @_; ROCm::Inference::_qi1_take($q->{h}) }

# asks the image being made to stop (it ends as failed with the error "cancelled", after its current step); 1 when one was being made
sub cancel { my ($q) = @_; ROCm::Inference::_qi1_cancel($q->{h}) }

# the whole image, waiting for it (scripts and tests; the server polls instead): PNG bytes
sub generate {
    my ($q, $prompt, %o) = @_;
    $q->start($prompt, %o) or die "qwen-image 1: an image is being made\n";
    select undef, undef, undef, 0.2 while $q->poll->{status} eq 'running';
    return $q->take;
}

sub DESTROY {
    my ($q) = @_;
    ROCm::Inference::_qi1_close($q->{h}) if $q->{h};
    $q->{h} = 0;
}

# TRELLIS.2 (an image to a textured 3D model, binary glTF): the files of a directory, read in place: the TRELLIS.2-4B checkpoints
# (DIR/TRELLIS.2-4B/ or DIR itself: pipeline.json and ckpts/), TRELLIS-image-large's sparse-structure decoder
# (DIR/TRELLIS-image-large/ckpts/, DIR/ckpts/ or DIR: ss_dec_conv3d_16l8_fp16.safetensors), DINOv3 (DIR or DIR/clip_vision:
# dino_v3_L_naf_fp32.safetensors) and, optional, BiRefNet (DIR or DIR/background_removal: birefnet.safetensors; without it only images
# with an alpha channel are cut out). The pipeline is engine code (src/trellis_image_to_3d.h); a job runs on a background thread, one at
# a time, so the caller polls it.
package ROCm::Inference::OCR;

# Nanonets-OCR2-3B (Qwen2.5-VL, 3B) on the engine: a picture (PNG or JPEG) to its transcription, with the checkpoint's chat template and the
# prompt (the OCR prompt by default). DIR: the checkpoint's directory (the two safetensors files and tokenizer.json). One job at a time:
# start($picture, prompt => TEXT, max_tokens => N) returns 1 when the job started and 0 while another runs; poll: 0 running, 1 done, -1
# failed, 2 none; take: the finished job's text (dies on a failure); finish: why that text ended ('stop', or 'length': cut at max_tokens); cancel: the running job stops after its current token. The language
# model's cache holds the prompt and the answer: 5120 rows (a picture's 2048 at most, a long prompt's 1000 and the answer's 2048; 3 GB).
my $ROWS = 5120;
sub cache_bytes { return $ROWS * 2048 * 4 * 2 * 36 }  # keys and values (float32, 2048 a row) of the 36 layers

sub files {
    my ($class, $dir) = @_;
    my %f = (shard1 => "$dir/model-00001-of-00002.safetensors", shard2 => "$dir/model-00002-of-00002.safetensors",
             tokenizer => "$dir/tokenizer.json");
    for my $k (qw(shard1 shard2 tokenizer)) { die "ocr: no file $f{$k}\n" unless -f $f{$k} }
    $f{bytes} = (-s $f{shard1}) + (-s $f{shard2});
    return \%f;
}

sub new {
    my ($class, $dir) = @_;
    my $f = $class->files($dir);
    my ($vocab, $merges) = ROCm::Inference::ZImage::_tokenizer($f->{tokenizer});
    my $h = ROCm::Inference::_ocr_open($f->{shard1}, $f->{shard2}, $vocab, $merges, $ROWS);
    return bless { h => $h, dir => $dir, files => $f }, $class;
}

sub start {
    my ($o, $picture, %opt) = @_;
    die "ocr: the picture is empty\n" unless defined $picture && length $picture;
    my $max = $opt{max_tokens} // 512;
    die "ocr: max_tokens: 1 to 2048, not '$max'\n" unless $max =~ /\A\d+\z/ && $max >= 1 && $max <= 2048;
    return ROCm::Inference::_ocr_start($o->{h}, $picture, $opt{prompt}, $max) == 0 ? 1 : 0;
}

sub poll { ROCm::Inference::_ocr_poll($_[0]{h}) }
sub take { ROCm::Inference::_ocr_take($_[0]{h}) }
sub finish { ROCm::Inference::_ocr_cut($_[0]{h}) ? 'length' : 'stop' }
sub cancel { ROCm::Inference::_ocr_cancel($_[0]{h}) }
sub DESTROY { ROCm::Inference::_ocr_close($_[0]{h}) if $_[0]{h} }

package ROCm::Inference::OCRChat;

# Surya 2.5 (Qwen3.5 with a character vocabulary; NAME.mmproj.gguf beside it) on the engine's chat path: a picture to its
# transcription, the default prompt's HTML (each block a <|Label|><|x0|><|y0|><|x1|><|y1|> header and its tags), as the text
# the server returns (to_text). The picture goes to the tower as the chat's image. A picture too large for the context is
# made smaller (the tower's max_pixels), never refused. start / poll / take / cancel as ROCm::Inference::OCR's: poll runs the
# stream for about $SLICE seconds at most and returns 0 while it goes on, so the server answers in between. Greedy (temperature
# 0), no thinking (the template has none), the loop guard on: a loop ends the answer with the text so far.
our $CTX = 20480;        # the context: the picture's tokens, the prompt and the answer
our $MAX_ANSWER = 8192;  # max_tokens's limit: a whole A4 page at 300 dpi is some 6000 characters' tokens
our $PROMPT = 'OCR this image to HTML. Each block is a div with data-label and data-bbox (x0 y0 x1 y1, normalized 0-1000).';
our $SLICE = 0.04;

sub files {
    my ($class, $gguf) = @_;
    (my $mm = $gguf) =~ s/\.gguf\z/.mmproj.gguf/ or die "ocr: $gguf is not a .gguf file\n";
    for ($gguf, $mm) { die "ocr: no file $_\n" unless -f $_ }
    return { model => $gguf, mmproj => $mm, bytes => (-s $gguf) + (-s $mm) };
}

# the context's keys and values: 6 full-attention layers (every 4th of 24), 2 KV heads of 256, 2 bytes an element
sub cache_bytes { return $CTX * 6 * 2 * 2 * 256 * 2 }

sub new {
    my ($class, $gguf) = @_;
    my $f = $class->files($gguf);
    my $m = ROCm::Inference::load_model($f->{model});
    ROCm::Inference::set_kv_type($m, 'f16');  # (the server's choice for a context under 32768)
    ROCm::Inference::kv_cache_init($m, $CTX);
    my $v = ROCm::Inference::vision_load($f->{mmproj});
    my ($n_out, $merge, $patch) = $v->info;
    die "ocr: the tower's output ($n_out) is not the model's width\n" unless $n_out == ROCm::Inference::hidden_size($m);
    # the picture's tokens: (patch * merge)^2 pixels each; the answer and a margin for the prompt come out of the context
    $v->{max_pixels} = ($CTX - $MAX_ANSWER - 512) * ($patch * $merge) ** 2;
    return bless { m => $m, v => $v, files => $f, state => 'none', text => '' }, $class;
}

sub start {
    my ($o, $picture, %opt) = @_;
    return 0 if $o->{state} eq 'running';
    die "ocr: the picture is empty\n" unless defined $picture && length $picture;
    my $max = $opt{max_tokens} // $MAX_ANSWER;
    die "ocr: max_tokens: 1 to $MAX_ANSWER, not '$max'\n" unless $max =~ /\A\d+\z/ && $max >= 1 && $max <= $MAX_ANSWER;
    my $msg = [{ role => 'user', content => [{ type => 'image' }, { type => 'text', text => $opt{prompt} // $PROMPT }] }];
    ROCm::Inference::reset($o->{m});  # each picture on an empty sequence (reuse_prefix 0 appends to what is there)
    my $c = ROCm::Inference::chat_start($o->{m}, $msg, {
        images => [$picture], vision => $o->{v}, max_new_tokens => $max, temperature => 0, loop_guard => 1,
        reuse_prefix => 0,
    });
    @$o{qw(c state text error)} = ($c, 'running', '', undef);
    return 1;
}

sub poll {
    my ($o) = @_;
    $o->_slice if $o->{state} eq 'running';
    return $o->{state} eq 'done' ? 1 : $o->{state} eq 'failed' ? -1 : $o->{state} eq 'running' ? 0 : 2;
}

# one slice of the stream: steps until it ends or $SLICE seconds have gone; 1 when the job is still running
sub _slice {
    my ($o) = @_;
    my $t0 = Time::HiRes::time();
    my $ok = eval {
        while (1) {
            my (undef, $going) = $o->{c}->step;
            if (!$going) {
                my ($content, $why) = $o->{c}->result;
                @$o{qw(state text)} = ('done', $content // '');
                $o->{stats} = { prompt => $o->{c}->prompt_tokens, tokens => $o->{c}->tokens, reason => $why };
                last;
            }
            last if Time::HiRes::time() - $t0 >= $SLICE;
        }
        1;
    };
    unless ($ok) {
        my $why = $@ || 'the stream failed';
        @$o{qw(state error)} = ('failed', $why);
        delete $o->{c};
    }
    return $o->{state} eq 'running' ? 1 : 0;
}

# the last job's counts: the prompt's tokens (the picture's included), the answer's tokens, the stop reason
sub stats { $_[0]{stats} }

# why the last job's text ended: 'stop', 'length' (cut at max_tokens or the end of the context) or 'repeat' (the loop guard's end)
sub finish {
    my ($o) = @_;
    my $why = ($o->{stats} || {})->{reason} // return 'stop';
    return $why == ROCm::Inference::STOP_REPEAT() ? 'repeat'
        : $why == ROCm::Inference::STOP_MAX_TOKENS() || $why == ROCm::Inference::STOP_CONTEXT_FULL() ? 'length' : 'stop';
}

sub take {
    my ($o) = @_;
    die "ocr: no finished job\n" unless $o->{state} eq 'done' || $o->{state} eq 'failed';
    my ($state, $text, $error) = @$o{qw(state text error)};
    @$o{qw(state text error c)} = ('none', '', undef, undef);
    die "ocr: " . ($error =~ s/ at \S+ line \d+\.?\n?\z//r) . "\n" if $state eq 'failed';
    return $text;
}

sub cancel {
    my ($o) = @_;
    return 0 unless $o->{state} eq 'running';
    $o->{c}{stream}->free if $o->{c} && $o->{c}{stream};
    @$o{qw(state error)} = ('failed', 'cancelled');
    delete $o->{c};
    return 1;
}

# to_text($raw): the transcription's plain text, as Nanonets's OCR gives it. Each block (its header and the tags up to the
# next header) becomes paragraphs: p, h1..h6 and div are paragraphs separated by an empty line, br a newline, li a "- " line
# (numbered in an ol), b i u span small big off, sup and sub keep their content, math is $...$, a table stays HTML (its
# closing tags added, data-cs / data-rs as colspan / rowspan, data-kind dropped). Entities are decoded. Image, Figure and
# Picture blocks without text are dropped; the other labels' text is kept. Pure Perl: no model.
sub to_text {
    my ($raw) = @_;
    return '' unless defined $raw;
    my @heads;  # [start, end, label] of each header
    while ($raw =~ /<\|([A-Za-z][\w\- ]*)\|>(?:<\|\d+\|>){0,4}/g) {
        push @heads, [ $-[0], $+[0], $1 ];
    }
    my @blocks;
    my $first = @heads ? substr($raw, 0, $heads[0][0]) : $raw;
    push @blocks, [ '', $first ] if $first =~ /\S/;
    for my $i (0 .. $#heads) {
        my $end = $i < $#heads ? $heads[$i + 1][0] : length $raw;
        push @blocks, [ $heads[$i][2], substr($raw, $heads[$i][1], $end - $heads[$i][1]) ];
    }
    my @paras;
    for my $b (@blocks) {
        my ($label, $body) = @$b;
        $body =~ s/<\|\d+\|>//g;
        my @p = _html_paragraphs($body);
        next if !@p && $label =~ /\A(?:Image|Figure|Picture)\z/i;
        push @paras, @p;
    }
    return join "\n\n", @paras;
}

my %ENT = (amp => '&', lt => '<', gt => '>', quot => '"', apos => "'", nbsp => ' ');
sub _entities {
    my ($t) = @_;
    $t =~ s/&(amp|lt|gt|quot|apos|nbsp);/$ENT{$1}/g;
    $t =~ s/&#[xX]([0-9a-fA-F]+);/_chr_or_space(hex $1)/ge;
    $t =~ s/&#(\d+);/_chr_or_space($1)/ge;
    $t =~ s/&amp;/&/g;
    return $t;
}
sub _chr_or_space { my ($n) = @_; return $n > 0x10FFFF ? ' ' : chr $n }

sub _attrs {  # the attributes of a table cell as written (name, value pairs), the converted ones
    my ($attrs, %drop) = @_;
    my @out;
    while ($attrs =~ /([\w:-]+)\s*=\s*("[^"]*"|'[^']*'|[^\s"'>]+)/g) {
        my ($name, $val) = (lc $1, $2);
        $val =~ s/\A["']|["']\z//g;
        next if $name eq 'data-kind';
        if ($name eq 'data-cs') { push @out, "colspan=\"$val\"" if $val =~ /\A\d+\z/ && $val > 1; next }
        if ($name eq 'data-rs') { push @out, "rowspan=\"$val\"" if $val =~ /\A\d+\z/ && $val > 1; next }
        push @out, "$name=\"$val\"";
    }
    return @out ? ' ' . join(' ', @out) : '';
}

# a table's HTML: <table>, <tr> and <td>/<th> with their closing tags, however the model left them out
sub _table {
    my ($t) = @_;
    my ($o, $td, $tr, $tbl) = ('', '', 0, 0);
    my $close_cell = sub { if ($td) { $o .= "</$td>"; $td = '' } };
    my $close_row = sub { $close_cell->(); if ($tr) { $o .= '</tr>'; $tr = 0 } };
    pos($t) = 0;
    while (pos($t) < length $t) {
        if ($t =~ /\G([^<]+)/gc) { $o .= $1 }
        elsif ($t =~ /\G<(\/?)([A-Za-z][\w:-]*)([^>]*)>/gc) {
            my ($close, $name, $attrs) = ($1, lc $2, $3);
            if ($name eq 'table') {
                if ($close) { $close_row->(); $o .= '</table>' if $tbl; $tbl = 0 }
                else { $o .= '<table>'; $tbl = 1 }
            } elsif ($name eq 'tr') {
                if ($close) { $close_row->() }
                else { $close_row->(); $o .= '<tr>'; $tr = 1 }
            } elsif ($name eq 'td' || $name eq 'th') {
                if ($close) { $close_cell->() }
                else { $close_cell->(); $o .= '<tr>' unless $tr; $tr = 1; $o .= "<$name" . _attrs($attrs) . '>'; $td = $name }
            } else {
                $o .= $close ? "</$name>" : "<$name" . _attrs($attrs) . '>';
            }
        } elsif ($t =~ /\G</gc) { $o .= '&lt;' }
    }
    $close_row->();
    $o .= '</table>' if $tbl;
    return $o;
}

sub _html_paragraphs {
    my ($html) = @_;
    my @out;
    my $cur = '';
    my @lists;  # the ol / ul open: [name, counter]
    my $pend;   # the marker of the open li ("2. " or "- "), written with the item's first text (an ol item that has its number in the text keeps its own)
    my $flush = sub {
        my $t = $cur;
        $cur = '';
        $t =~ s/[ \t]+/ /g;
        $t =~ s/ *\n */\n/g;
        $t =~ s/\A\s+|\s+\z//g;
        push @out, $t if length $t;
    };
    my %block = map { $_ => 1 } qw(p h1 h2 h3 h4 h5 h6 div);
    pos($html) = 0;
    while (pos($html) < length $html) {
        if ($html =~ /\G([^<]+)/gc) {
            (my $t = _entities($1)) =~ s/\s+/ /g;
            if (defined $pend && $t =~ /\S/) {  # the item's first text: its marker, unless the text has the ol's number already
                $cur .= $pend unless $pend =~ /\A\d/ && $t =~ /\A\s*\d+[.)](?:\s|\z)/;
                $pend = undef;
            }
            $cur .= $t;
        } elsif ($html =~ /\G<table\b[^>]*>.*?(?:<\/table\s*>|\z)/gcis) {
            my $raw = $&;
            $flush->();
            push @out, _table($raw);
        } elsif ($html =~ /\G<math\b[^>]*>(.*?)(?:<\/math\s*>|\z)/gcis) {
            my $inner = $1;
            $inner =~ s/<[^>]*>//g;
            $cur .= '$' . _entities($inner) . '$';
        } elsif ($html =~ /\G<(\/?)([A-Za-z][\w:-]*)([^>]*)>/gc) {
            my ($close, $name) = ($1, lc $2);
            if ($block{$name}) {
                $flush->();
            } elsif ($name eq 'br') {
                $cur .= "\n" unless $close;
            } elsif ($name eq 'li') {  # the items of a list are lines of one paragraph
                if (!$close) {
                    $cur .= $pend if defined $pend;  # (the item before had no text: its marker goes)
                    $cur .= "\n" if length $cur && $cur !~ /\n\z/;
                    $pend = @lists && $lists[-1][0] eq 'ol' ? ++$lists[-1][1] . '. ' : '- ';
                }
            } elsif ($name eq 'ol' || $name eq 'ul') {
                $cur .= $pend if defined $pend;
                $pend = undef;
                $flush->();
                if ($close) { pop @lists } else { push @lists, [ $name, 0 ] }
            }
            # (other tags: b i u span small big sup sub and the rest keep their text)
        } elsif ($html =~ /\G</gc) {
            $cur .= '<';
        } else {
            last;
        }
    }
    $flush->();
    return @out;
}

package ROCm::Inference::Trellis2;

my @T2_CKPTS = qw(ss_flow_img_dit_1_3B_64_bf16 slat_flow_img2shape_dit_1_3B_512_bf16 slat_flow_img2shape_dit_1_3B_1024_bf16
                  shape_dec_next_dc_f16c32_fp16 slat_flow_imgshape2tex_dit_1_3B_512_bf16 slat_flow_imgshape2tex_dit_1_3B_1024_bf16
                  tex_dec_next_dc_f16c32_fp16);

# the files of DIR: { trellis2_dir, ss_dec, dinov3, birefnet (undef: none), all => [every file] }; dies when one is missing.
# comfyui => MODELS: a ComfyUI models directory searched too for DINOv3 (clip_vision/) and BiRefNet (background_removal/)
# turbo => 1: the distilled model, DIR/TRELLIS.2-Turbo (its own pipeline.json and ckpts/: 4 steps, no guidance, read from the
# pipeline.json by the engine; its ckpts/ share most files with TRELLIS.2-4B). Everything else is shared with the 4B model.
sub files {
    my ($class, $dir, %o) = @_;
    my @comfy = grep { defined && length } $o{comfyui};
    my ($first) = sub { (grep { -f } @_)[0] };
    my $t2;
    if ($o{turbo}) {
        $t2 = "$dir/TRELLIS.2-Turbo";
        die "trellis2: no TRELLIS.2-Turbo directory (pipeline.json and ckpts/) in $dir\n"
            unless -f "$t2/pipeline.json" && -d "$t2/ckpts";
    } else {
        ($t2) = grep { -f "$_/pipeline.json" && -d "$_/ckpts" } ("$dir/TRELLIS.2-4B", $dir);
        die "trellis2: no TRELLIS.2-4B directory (pipeline.json and ckpts/) in $dir\n" unless $t2;
    }
    my @ck = map { "$t2/ckpts/$_.safetensors" } @T2_CKPTS;
    for my $f (@ck) { die "trellis2: no file $f\n" unless -f $f }
    my $ss = $o{ss_dec} // $first->(map { "$_/ss_dec_conv3d_16l8_fp16.safetensors" } "$dir/TRELLIS-image-large/ckpts", "$dir/ckpts", $dir);
    die "trellis2: no ss_dec_conv3d_16l8_fp16.safetensors (TRELLIS-image-large's ckpts) in $dir\n" unless $ss && -f $ss;
    my @dd = ($dir, "$dir/clip_vision", map { "$_/clip_vision" } @comfy);
    my $dino = $o{dinov3} // $first->(map { "$_/dino_v3_L_naf_fp32.safetensors" } @dd);
    die "trellis2: no dino_v3_L_naf_fp32.safetensors in " . join(', ', @dd) . "\n" unless $dino && -f $dino;
    my $bir = $o{birefnet} // $first->(map { "$_/birefnet.safetensors" } $dir, "$dir/background_removal", map { "$_/background_removal" } @comfy);
    return { trellis2_dir => $t2, ss_dec => $ss, dinov3 => $dino, birefnet => $bir,
             all => [ "$t2/pipeline.json", @ck, $ss, $dino, grep { defined } $bir ] };
}

# the bytes of the files (the memory the models take when loaded: they are registered for the device)
sub bytes {
    my ($class, $dir, %o) = @_;
    my $f = $class->files($dir, %o);
    my $n = 0;
    $n += (stat $_)[7] // 0 for @{ $f->{all} };
    return $n;
}

sub new {
    my ($class, $dir, %o) = @_;
    my $f = $class->files($dir, %o);
    my $h = ROCm::Inference::_t2_open(@$f{qw(trellis2_dir ss_dec dinov3)}, $f->{birefnet});
    return bless { h => $h, dir => $dir, files => $f }, $class;
}

sub has_background_removal { my ($t) = @_; ROCm::Inference::_t2_has_background_removal($t->{h}) }

# $t->start($image_bytes, resolution => 1024, seed => 0, faces => 700000, texture_size => 4096, remove_background => 'auto',
# texture => 1, format => 'glb', size_mm => 100, hollow_mm => 0, drain_mm => 3): 1 when the job started, 0 when one is running already. The image: PNG, JPEG, BMP,
# GIF or TGA bytes. remove_background: 'auto' (the alpha when the image has one, else BiRefNet), true (BiRefNet) or false (the whole
# image). texture false: the mesh alone (faster). format 'stl': a binary STL of the mesh (no texture, for 3D printing), its largest
# side size_mm millimetres (0: the mesh's units). Without texture the mesh is rebuilt as a closed solid (src/trellis_solid.h).
# hollow_mm (an STL): hollow, the walls this thick, at least 2 (0: solid); drain_mm (3): each hollow's drain hole, from its lowest point down (0:
# none). Dies on a bad image or option.
sub start {
    my ($t, $image, %o) = @_;
    my $rb = $o{remove_background} // 'auto';
    $rb = $rb eq 'auto' ? -1 : $rb ? 1 : 0;
    my $fmt = $o{format} // 'glb';
    die "ROCm::Inference::Trellis2: format: glb or stl, not '$fmt'\n" unless $fmt =~ /\A(?:glb|stl)\z/;
    my $tex = (exists $o{texture} && !$o{texture}) ? 0 : $o{texture_size} // 4096;
    my $r = ROCm::Inference::_t2_start($t->{h}, $image, $o{resolution} // 1024, $o{seed} // 0, $o{faces} // 700000,
                                        $tex, $rb, $fmt eq 'stl' ? 1 : 0, $o{size_mm} // 100, $o{hollow_mm} // 0, $o{drain_mm} // 3);
    return $r == 0 ? 1 : 0;
}

# the directory of the stage outputs (the sparse structure, the shape latents: a job resumes from them, and another job on the same
# image and seed reuses them); undef or '': none. The jobs started after this use it.
sub cache_dir { my ($t, $dir) = @_; ROCm::Inference::_t2_set_cache_dir($t->{h}, $dir); return $t }

# the job: { status => running | done | failed | none, stage, step, steps, seconds }
sub poll {
    my ($t) = @_;
    my ($st, $stage, $step, $steps, $secs) = ROCm::Inference::_t2_poll($t->{h});
    my %name = (0 => 'running', 1 => 'done', -1 => 'failed', 2 => 'none');
    return { status => $name{$st} // 'none', stage => $stage, step => $step, steps => $steps, seconds => $secs };
}

# the finished job's GLB bytes (the job is cleared); dies with the error of a failed job
sub take { my ($t) = @_; ROCm::Inference::_t2_take($t->{h}) }

# asks the running job to stop (it ends as failed with the error "cancelled"); 1 when a job was running, else 0
sub cancel { my ($t) = @_; ROCm::Inference::_t2_cancel($t->{h}) }

sub DESTROY {
    my ($t) = @_;
    ROCm::Inference::_t2_close($t->{h}) if $t->{h};
    $t->{h} = 0;
}

package ROCm::Inference::Speech;

sub new {
    my ($class, $talker, $codec) = @_;
    my $h = ROCm::Inference::_speech_open($talker, $codec);
    return bless { h => $h, talker => $talker, codec => $codec }, $class;
}

# ($samples, $frames) = $s->speak($text, voice => $voice, language => 'english', temperature => 0.9, top_k => 50,
# repetition_penalty => 1.05, sub_temperature => 0.9, sub_top_k => 50, seed => 0, max_frames => 2048)
# ($codes, $frames, $spk) = $s->make_voice($samples24k): a voice from a clip (packed float32 samples at 24 kHz): the reference's
# codec frames (packed int32, frames x 16), the frame count, the speaker embedding (packed float32); the caller adds the
# transcript (ref_text) and writes it with speech_voice_write
sub make_voice {
    my ($s, $samples) = @_;
    return ROCm::Inference::_speech_make_voice($s->{h}, $samples);
}

sub speak {
    my ($s, $text, %o) = @_;
    my $v = $o{voice} or die "speak: voice => {ref_text, frames, codes, spk}\n";
    my ($samples, $frames) = ROCm::Inference::_speech_speak($s->{h}, $text, $v->{ref_text}, $o{language} // 'english',
        $v->{codes}, $v->{spk}, $v->{frames}, $o{temperature} // 0.9, $o{top_k} // 50, $o{repetition_penalty} // 1.05,
        $o{sub_temperature} // 0.9, $o{sub_top_k} // 50, $o{seed} // 0, $o{max_frames} // 2048);
    return wantarray ? ($samples, $frames) : $samples;
}

# $s->last_gpu: 1 when the last speak ran its talker on the GPU, 0 on the CPU (the host path)
sub last_gpu {
    my ($s) = @_;
    return ROCm::Inference::_speech_last_gpu($s->{h});
}

sub DESTROY {
    my ($s) = @_;
    ROCm::Inference::_speech_close($s->{h}) if $s->{h};
    $s->{h} = 0;
}

package ROCm::Inference;

1;

__END__

=head1 NAME

ROCm::Inference - LLM inference on AMD Strix Halo (gfx1151) through libinference

=head1 SYNOPSIS

    use ROCm::Inference qw(:all);

    my $m = load_model('/dev/shm/models/Qwen3.5-4B-ROCMFP4.gguf');
    kv_cache_init($m, 8192);

    # Plain generation, streamed
    my ($ids, $why) = generate($m, tokenize($m, 'The capital of France is'), {
        max_new_tokens => 32,
        temperature    => 0,
        on_token       => sub { my ($token, $text) = @_; print $text; return 0 },
    });

    # Chat: the model's own template, rendered with Minijinja; each turn reuses the previous ones
    my @messages = ({ role => 'user', content => 'Name three primary colors.' });
    my $reply = chat($m, \@messages, { vars => { enable_thinking => 0 } });
    push @messages, { role => 'assistant', content => $reply },
                    { role => 'user', content => 'And three secondary colors?' };
    print chat($m, \@messages, { vars => { enable_thinking => 0 } }), "\n";

    # Thinking, streamed by kind ('reasoning', 'content', 'tool_call'), at most 256 tokens of it; the reply
    # message keeps the reasoning and any tool calls for the next turn
    my ($answer, $why, $msg) = chat($m, \@messages, {
        vars                => { enable_thinking => 1, tools => \@tools },
        max_thinking_tokens => 256,
        on_delta            => sub { my ($text, $kind) = @_; print $kind eq 'content' ? $text : ''; return 0 },
    });
    push @messages, $msg;    # { role => 'assistant', content, reasoning_content, tool_calls }

=head1 DESCRIPTION

A thin XS mapping of the inference C library (F<src/inference.h> in the rocm-hip repository): one function
per C function, the model handle first. Errors die with the library's message. Text goes in and out as Perl
character strings, token lists as array references. Chat templates are rendered in Perl with L<Minijinja>.

=head1 FUNCTIONS

=over

=item load_model($path [, { stage => $dir }]) / free_model($m)

Load a GGUF model (memory-mapped, zero-copy). The handle frees itself when it goes out of scope.

C<stage>: copy the tensors the GPU reads into one stage file in C<$dir> (a tmpfs, best mounted C<huge=always>, e.g.
F</dev/shm>) and map them from there, leaving what only the CPU reads (token embeddings with a separate LM head,
Qwen3.8's PLE table) mapped from the GGUF on disk. On 2 MB pages the model is pinned much faster, and the stage file
stays: a later load of the same files maps it again without copying (it is named after the files' identity and
the tensors staged; delete F<$dir/rocm-inference-stage-*.bin> to free it). Without room in C<$dir> or in memory the
GGUF is mapped directly, as without the option. C<stage_info($m)> says which: C<"staged PATH (N MB)">,
C<"reused PATH (N MB)"> or C<"not staged: WHY">. When not asked for: how much of the mapped GGUF is on 2 MB pages,
C<"not staged; X of Y MB on 2 MB pages"> (the GGUF is mapped for them; a file the page cache holds in 4 KB pages
stays so until it is read again: C<$ENV{GGUF_RECACHE} = 1> before C<load_model> does that, or the server's
C<--recache>).

=item load_begin($path [, { stage => $dir }]) / prefetch_begin($path)

A load in steps, for a program that goes on with other work while the model's file comes in from the disk (most of
a cold load: Qwen3.8-27B, 14.5 GB, 3.3 s cold against 0.36 s from the page cache). C<load_begin> opens and maps
the GGUF and returns a C<ROCm::Inference::Load>. The file is read in 16 MB pieces (C<MADV_POPULATE_READ>), sent to
io_uring a few at a time, which reads them on its own kernel workers: C<< $l->step >> takes the pieces done and
sends the next (it does not wait), and returns 1 once all is read, 0 while there is more (it dies when a read
fails); C<< $l->fd >> is the ring's descriptor, readable when pieces are done (a number for C<select> or
C<IO::Select>; do not close it). Where io_uring cannot be had (C<INFERENCE_LOAD_URING=0>, a seccomp filter, an
older kernel), C<< $l->fd >> is -1 and C<< $l->step($ms) >> reads pieces on this thread for about C<$ms>
milliseconds (10 by default; 7 ms at most a piece from an NVMe disk). C<< $l->progress >> is the part read, 0 to
1, and C<< $l->bytes >> how much it reads (not the tensors the CPU reads a few rows of, such as a PLE
table: 21.8 GB of Qwen4-35B-A3B's 41.7 GB file; 0 when it reads none ahead); C<< $l->finish >> loads the model
from the same mapping (what C<load_model> does after its read: 0.05 s of registration for that file read in) and
returns it, as C<load_model> would; called before the last step, it reads the rest itself. C<prefetch_begin>
reads another file in the same way (a vision tower), loads nothing, and its pages stay cached when the object
goes, for the load that maps the file next. A file larger than 3/4 of the memory is not read ahead (its first
step says all is read). C<$ENV{GGUF_RECACHE}> applies at C<load_begin> and
C<prefetch_begin>. The server reads a model so (C<--no-readahead>: as before).

    my $l = load_begin($path);
    until ($l->step(10)) {
        ... other work, or, with nothing to do, wait for the ring:
        IO::Select->new($l->fd)->can_read(0.1) if $l->fd >= 0;
    }
    my $m = $l->finish;

=item model_info($path)

What a GGUF file is, from its header alone (mapped, not loaded: cheap enough to scan a directory with), as a hash
reference: C<kind> (C<chat>, C<embedding>, C<draft>: an MTP head for the model it was made for, see
C<set_draft_model>; or C<unsupported>, with C<why>: not a model, an architecture or a tensor type this engine does
not run), C<arch>, C<n_ctx_train> (0 if not given), C<files> and C<bytes> (a split model is given by its
F<-00001-of-0000N> file: all its files), C<kv_bytes_per_token> (K and V of one position as F16 over the attention
layers: an estimate of the KV cache, Q8_0 about half, Q4_0 a quarter). Dies if the file is not a GGUF.

C<sampling>, when the file has any of C<general.sampling.temp>, C<top_k>, C<top_p> or C<min_p>: a hash reference
with only the keys it has, C<temperature>, C<top_k>, C<top_p>, C<min_p> (the floats to six significant digits, so
0.949999988 reads 0.95). A value of another type than its key's is logged (INFERENCE_VERBOSE) and left out. The
server takes these as the model's own sampling defaults: a request's value wins, see the server's C<sampling_fallback>.

=item merge_sampling(\%request, \%model_sampling, \@fallback)

The rule the server applies to a request's sampling options (temperature, top_k, top_p, min_p) against the model's
own (C<model_info>'s C<sampling>). Per key: the request's value wins; a key the request does not give takes the
model's value when it has one; a key named in C<@fallback> is the request's value only as a fallback (the model's
value wins when it has one). Changes C<%request> in place and returns it. Keys other than the four are left alone.

=item quantize($dst_type, $src_type, $bytes, $n_rows, $n_cols, $n_threads)

C<$n_rows> rows of C<$n_cols> values of ggml type C<$src_type> (any type the engine decodes), given as a byte
string, re-encoded as C<$dst_type> on the CPU: F32 (0), F16 (1), BF16 (30), Q8_0 (8), Q4_0_ROCMFP4 (100) or
Q4_0_ROCMFP4_FAST (101), the same bytes as the reference quantizers write without an importance matrix. Returns
the encoded rows as a byte string. C<$n_threads> (default 0: one a core) encoder threads. No model is needed and
the GPU is not used. Dies on a type it cannot decode or encode, on rows that are not whole blocks, or on short
input. ROCm::Inference::Convert and bin/rocm-convert build whole-file conversion on it.

=item quantize_fp8_blocks($dst_type, $fp8_bytes, $scale_bytes, $n_rows, $n_cols, $block_rows, $block_cols, $scale_cols, $n_threads)

The same from FP8 e4m3fn weights (one byte a value) with a float32 scale per C<$block_rows> x C<$block_cols>
block (a Hugging Face checkpoint's C<weight_scale_inv>, C<$scale_cols> a row): each value is fp8 times its
block's scale, then encoded. The rows start at a row that starts a block. bin/rocm-convert reads FP8 releases
with it.

=item json_decode($bytes)

JSON (UTF-8 bytes) as Perl data, for the converter's F<config.json> and F<tokenizer.json> (which take JSON::PP
minutes): objects as hash references, arrays as array references, booleans as Perl's true and false.

=item health_start($dir)

Starts the machine's health sampler (libinference's thread, see ARCHITECTURE.md): five readings a second of the
temperatures, power, load and memory, kept in memory (the last ten minutes) and, with C<$dir>, saved there (a text
line a sample, synced; a start after a crash logs the last ten seconds before it). C<$dir> undef: memory only.
Returns 1; croaks with the library's reason when it cannot start (the server logs that and goes on without it).

=item health_stop()

The sampler's clean stop: its stop line is written and its thread joined. Only a clean stop is taken as one: a
process that dies without it leaves a crash for C<health_crashes>.

=item health_activity($text)

What the server does now, for the records: a short text (at most 120 bytes; C<""> when nothing runs), set when it
changes. Cheap, and callable before C<health_start>.

=item health_now()

The last sample and the sampler's state as JSON bytes (C<GET /v1/health/now>); undef when the sampler is not
running. The fields are in the order the records give them.

=item health_history($since, $until, $step, $max)

The records from C<$since> to C<$until> (Unix seconds) as JSON bytes (C<GET /v1/health/history>): the raw samples
when C<$step> is 0, else the means per C<$step> seconds with the minimum and maximum, at most C<$max> rows.

=item health_crashes()

The crashes kept, newest first, as JSON bytes (C<GET /v1/health/crashes>): a machine that restarted with no clean
stop before it, or a server that stopped so. Undef when the sampler is not running.

=item exp_neg_f32($bytes)

C<-expf(x)> for each float32 of a byte string (the converter's C<ssm_a = -exp(A_log)>, rounded as float32).

=item quant_row_size($type, $n_cols)

Bytes of one row of C<$n_cols> values of a ggml type; 0 if the engine does not know the type or the row is not
whole blocks of it.

=item quant_can_encode($type)

1 when C<quantize> can write C<$type>.

=item kv_cache_init($m, $n_ctx)

Allocate the context (KV cache and recurrent state) for C<$n_ctx> tokens. Required before generating.

=item tokenize($m, $text) / detokenize($m, \@ids)

Special tokens written in the text (e.g. C<< <|im_start|> >>) become their ids.

=item generate($m, \@prompt, \%options)

Continues the current sequence with the prompt tokens and generates. Returns C<(\@ids, $stop_reason)>.
Options: C<max_new_tokens> (256), C<temperature> (0.8; 0 = greedy), C<top_k>, C<top_p>, C<min_p>,
C<repeat_penalty>, C<presence_penalty> (subtracted from the logits of the last C<repeat_last_n> tokens), C<repeat_last_n>, C<seed>, C<stop> (array ref of strings), C<ignore_eog>,
C<reuse_prefix> (the prompt is the whole sequence; the shared prefix is reused), C<checkpoint_tail>, and
C<on_token> (called with the token id and the text that is ready; return true to stop), and C<logprobs> (true: each
emitted token's log-probability is kept; read it in C<on_token> with C<last_logprobs($m)>: the log of the raw
softmax, as OpenAI's logprobs) with C<logprob_top> (0 to 20: the most probable alternatives kept as well, highest
first; C<last_logprobs> gives C<{ token, logprob, top =E<gt> [[id, logprob], ...] }>, or undef).

=item store_open($m, $dir [, $snapshot_every = 4]) / store_close($m)

Attach a KV block store: a directory (e.g. under F</dev/shm>) that holds the KV cache of every full
block of every sequence as a file named by the chained hash of its tokens, plus recurrent-state snapshots
every C<$snapshot_every> blocks (sparser with depth: 8 per doubling past 16 x C<$snapshot_every>) and at the end of
each prompt. Prompts generated with C<reuse_prefix> then start from the longest prefix any process stored, mapped in
place without copying. The files are plain: delete them to evict (the library touches them when used), move them to
other storage and back.

=item store_set_lazy($m, $lazy)

With a true C<$lazy>, a prompt's end snapshot is held in memory (one per sequence) and written only when the sequence
leaves that conversation (a prompt that diverges before it, C<reset>, C<store_close>, freeing the model): a
conversation that goes on writes none. False (the default) writes one at every prompt's end.

=item store_stats($m)

A hash ref: C<blocks_published>, C<blocks_attached>, C<snapshots_saved>, C<snapshots_restored>,
C<snapshots_dropped> (superseded prompt ends deleted), C<snapshots_held> (prompt ends held instead of written: lazy),
C<on_disk> (1: the store is not on tmpfs, so the KV cache stays in /dev/shm and blocks are published as copies),
C<tokens_from_store>, C<block_tokens>, C<block_bytes>, C<snapshot_bytes>.

=item store_block_names($m, \@ids)

The store file names of the token list's full blocks, in order (e.g. to keep a system prompt from eviction).

=item set_draft_model($m, $path) / set_draft_model($m, undef)

Load an MTP draft head for speculative decoding (Qwen3.8-Flash-Next: a nextn sidecar GGUF such as
F<mtp-Qwen3.8-Flash-Next-Q4_0_ROCMFP4_FAST.gguf>, or the model's own file when it carries its MTP block: nothing more
is loaded or pinned), or unload it. C<generate> then decodes each token
together with the head's guesses of the next ones and keeps each guess that is the token sampled anyway: the
same tokens as without the head, for any sampling options, up to three times as many per pass when the head
guesses well. Dies when the file is not a head for this model (or is the model's own, without an MTP block). Before or after
C<kv_cache_init>.

=item set_prefill_batch($m, $n_tokens)

Tokens per prefill micro-batch, 16 to 8192, or 0 for the default (2048 for MoE models, 1024 for dense ones).
Larger batches speed up long prompts on MoE models (up to ~10%: each expert's weights are read once per batch)
at the cost of scratch memory (about 1 MB per token on Qwen3.8-Flash-Next; Gemma-4's sliding-window ring also
grows with it); no gain for dense models. Before C<kv_cache_init>; dies after it.

=item set_kv_type($m, 'f16' | 'q8_0' | 'q4_0')

The KV cache's element type: C<f16> (the default), C<q8_0>, int8 with an fp16 scale per 32 values as llama.cpp's
C<-ctk q8_0 -ctv q8_0>: about half the memory, so twice the context in the same RAM, and faster decoding at long
contexts (Qwen3.6-35B at 32k: 640 -> 340 MB), or C<q4_0>, 4-bit values with an fp16 scale per 32 (as C<q4_0>):
about a quarter of the memory, less exact. Gemma-4's sliding-window layers keep at least C<q8_0>: with C<q4_0>
asked, their ring (C<set_swa_ring>) is C<q8_0> (about 100 MB more for 26B-A4B), and the whole cache is when the
context is too short for a ring; 4 bits there turn a plain prompt's greedy continuation into nonsense. Before
C<kv_cache_init>; dies after it.

=item set_swa_ring($m, $positions), swa_ring($m)

Models with sliding-window attention layers (Gemma-4) keep those layers' KV cache as a ring of their last
positions instead of the whole context: at 128k positions about 3 GB instead of 31 GB for Gemma-4 26B-A4B.
C<$positions>: -1 (the default) the smallest power of two that holds the window plus a prefill batch; N > 0 at
least N positions, i.e. more history for reusing a prefix (C<generate>'s C<reuse_prefix>, C<chat>: a
conversation continues where the ring still holds the window before the shared prefix, otherwise its prompt is
processed again from the start); 0 no ring, every layer keeps its whole history, which a block store
(C<store_open>) needs. Before C<kv_cache_init>; dies after it. C<swa_ring> returns the ring's positions after
C<kv_cache_init>, 0 when there is none (other models, C<set_swa_ring($m, 0)>, or a context no longer than the
ring would be).

=item set_draft_tokens($m, $n)

Guesses per pass with a draft head: 1 to 3, or 0 (the default) to choose 2 or 3 per pass from how well the
head has been guessing (3 pays off on code and chat replies). Dies outside that range.

=item chat_render($m, \@messages, %vars) / chat($m, \@messages, \%options)

Render a conversation with the model's chat template / render it and generate the reply.
The template is rendered by L<Minijinja> with what chat templates expect of Python's Jinja: string and dict
methods (C<startswith>, C<endswith>, C<split>, C<strip>, C<lstrip>, C<rstrip>, C<replace>, C<upper>,
C<lower>, C<get>, C<items>), C<tojson> as C<json.dumps> writes it, C<raise_exception>, and the plain Perl
values of C<enable_thinking> / C<add_generation_prompt> as booleans. Text is passed and returned as Perl
character strings. Needs Minijinja 0.1.1 or later.

=item thinking_levels($render)

The thinking levels a chat template knows as its C<reasoning_effort>: C<$render-E<gt>($level)> renders a short chat
with that level (C<undef>: none) and dies when the template refuses it. Returns C<undef> when the template does not
read the variable (thinking is on or off), else a hash of each of C<@ROCm::Inference::THINKING_LEVELS> (low, medium,
high, xhigh, max) to the template's own level: the same, or the nearest one it has (the higher of two as near).

C<chat> splits the reply at its tags into reasoning, content and tool calls: Qwen / Nemotron's
C<< <think> >> ... C<< </think> >> and C<< <tool_call> >> ... C<< </tool_call> >>
(C<%ROCm::Inference::REPLY_TAGS>), or Gemma-4's C<< <|channel>thought >> ... C<< <channel|> >> and
C<< <|tool_call> >> ... C<< <tool_call|> >>, or Llama 3's tool calls (C<< <|python_tag|> >> and JSON, or a reply
that is just a C<< {"name": ..., "parameters": {...}} >> object: content that starts with C<{> is held back
until the reply ends); C<reply_tags($m)> picks the set (C<%ROCm::Inference::REPLY_TAG_SETS>)
whose tags the model's chat template writes. A generation prompt that opens the reasoning (Qwen3.5+ with
thinking on) starts the reply in it. It returns the content,
and in list context also the stop reason and the reply as a message to push onto the conversation:
C<< { role => 'assistant', content, reasoning_content, tool_calls } >>, the tool calls as
C<< { type => 'function', function => { name, arguments => { ... } } } >> (Qwen3.5+ XML parameters as the model
wrote them, Qwen3 JSON decoded, Gemma-4's C<< call:name{key:value,...} >> decoded; blocks that parse as none of
those in C<invalid_tool_calls>). The templates render
such a message back as the model wrote it, so the next turn reuses it. Options beyond C<generate>'s:
C<vars> (template variables), C<on_delta> (C<< sub { my ($text, $kind) = @_; return $stop } >>: the reply
streamed by kind, C<reasoning>, C<content> or C<tool_call>, without the tags; reasoning and content trimmed as
the templates trim them, so the deltas of a kind add up to the message's field) and C<max_thinking_tokens>
(after that many reasoning tokens, close the reasoning as the model would and go on with the answer).

C<loop_guard> (true: the loop guard, C<ROCm::Inference::LoopGuard>, is on; off by default) stops a reply that
repeats one stretch of text for ever. A loop in the reasoning is closed as an exhausted budget is, once (the
answer goes on; the budget is not needed for it); a second one, or a loop in the content or a tool call, ends the
reply: its reason is C<STOP_REPEAT>, and the message has C<repetition> ({ period, repeats, kind }, and after_reasoning when the reasoning had looped first) and no tool
calls when the loop was in one. C<on_loop> (C<< sub { my ($loop) = @_ } >>) is called when a loop is found, with
C<period>, C<repeats>, C<kind> and C<tokens> (the reply's tokens so far).

=item ROCm::Inference::LoopGuard

C<< my $g = ROCm::Inference::LoopGuard->new >>, then C<< $g->feed($text, $kind) >> with the reply's pieces as
they stream (C<$kind>: C<reasoning>, C<content> or C<tool_call>). It returns undef, or when the reply loops
C<< { period => chars, repeats => n, kind => $kind } >>. It is text based and cheap: it keeps the last 24000
characters of the current kind (a change of kind starts over), checks each time 128 new characters came, and looks
for a period of at most 1000 characters among the last 64 characters' earlier places. A prose loop (a reasoning, or
content outside a code fence, with two words of two or more letters in its period) is one that repeats 24 times
over 400 characters, or has a period of 200 characters or more and repeats 8 times; any other loop (a tool call,
code, tables, rows of zeros) is one that covers 12000 characters and repeats 24 times. C<reset> starts over.

=item seq_new($m), seq_select($m, $seq), seq_current($m), seq_free($m, $seq)

Several conversations on one model, each with its own KV cache (of C<kv_cache_init>'s size), recurrent state and
history. C<seq_new> returns a new sequence's number; the calls that generate work on the selected one
(C<seq_select>, a swap of pointers, no copy). Sequence 0 is the model's own and cannot be freed.

=item stream_begin($m, \@prompt, \%options), chat_start($m, \@messages, \%options)

Generation one token per step on the selected sequence, so that several sequences can be interleaved; the options
of C<generate> / C<chat> but the callbacks, plus C<prefill_chunk>: prefill the prompt in steps of at most that many
tokens instead of all at the start (a step that prefills returns no token: -1, no text), so that other sequences'
steps go on in between. C<< $stream->step >> returns C<($token, $text, $going, $reason)>, C<< $chat->step >> returns
C<(\@deltas, $going)>, the reply's new pieces as C<[$text, $kind]>, and C<< $chat->result >> then C<($content,
$reason, $message)> as C<chat> does; C<< $chat->prompt_tokens >> is the prompt's length. A step selects its
sequence. C<< $stream->set_prefill_chunk($n) >> (a chat's: C<< $chat->{stream} >>) changes the chunk of a stream begun
with C<prefill_chunk> from its next step on (false for a stream begun without it): short steps while other work waits
between them.

=item step_streams(@streams), step_chats(@chats)

One step of each of several streams / chats (on different sequences) in one forward pass: batched decoding, each
weight read once for all of them (about 3.5 times the tokens per second of stepping 8 in turn), with the same
tokens. Returns one C<[$token, $text, $going, $reason]> / C<[\@deltas, $going]> per stream / chat.

=item embedding_dim($m), embed($m, \@ids [, $normalize = 1])

Embedding models (EmbeddingGemma: GGUF architecture C<gemma-embedding>; after C<kv_cache_init>, whose length is the
longest input, at most 2048 tokens): C<embedding_dim> is the embedding's length (0 for other models), C<embed>
returns the embedding of one input's token ids (C<tokenize>'s, with BOS and EOS) as an array reference, scaled to
length 1 unless C<$normalize> is 0. Dies when the input is longer than the KV cache.

=item whisper_load($gguf)

A speech model (Whisper, rocm-convert of its checkpoint; the engine on the host, src/whisper.{h,cpp}).
C<< $w->transcribe($wav_bytes, language => 'en') >> returns the text (UTF-8, with its leading space) and in list context
the token count. The input is a WAV file (PCM 8 to 32 bits or float, any rate, converted to 16 kHz mono) of any length:
clips over 30 s are transcribed in windows (the long form); another format dies. C<< $w->start($wav_bytes, language => 'en') >>
runs the same transcription on the model's background thread (1 when it started, 0 while another runs); C<poll> (0 running,
1 done, -1 failed, 2 none), C<take> (the text; dies on a failure) and C<cancel> (1 when the running one stops at its next
token or window, 0 when none runs) follow it. The model's close cancels a running transcription.

=item nemotron_load($gguf)

The live speech model (nvidia/nemotron-speech-streaming-en-0.6b, English, cache-aware RNN-T; rocm-convert of its
checkpoint, F32), as a C<ROCm::Inference::Nemotron>. C<< $m->stream($lookahead) >> is a live stream: the look-ahead is 0,
1, 6 or 13 encoder frames of 80 ms (1 by default). C<< $s->start($pcm16, final => 1) >> pushes audio (16-bit mono PCM at
16 kHz) on the model's background thread, one push at a time: 1 when it started, 0 while another runs. C<job> (0 running,
1 done, -1 failed, 2 none), C<take> (the push's frames; dies on a failure), C<events> (the [token id, frame] pairs committed
since the last call), C<text>, C<ended> and C<frames> give the stream's state. The encoder runs on the GPU.

=item vision_load($mmproj), image_prompt($m, $vision, \@ids, \@images), set_mm, mm_rope_delta

Qwen3.5 with images (the vision tower of C<rocm-convert --mmproj>). C<vision_load> opens the tower as a
C<ROCm::Inference::Vision>: C<< $v->info >> is (n_out, merge, patch, temporal, mean, std), C<< $v->pixels($bytes) >>
the image processor on an image file's bytes (PNG, JPEG: rows, grid height, grid width) and C<< $v->encode($rows, $h,
$w) >> the merged features. A chat takes the images with C<< chat($m, \@messages, { images => [$bytes, ...], vision =>
$v }) >>: the prompt's C<image_pad> tokens are expanded to the images' token counts, and the prompt is prefilled whole
from a reset, with the features and the M-RoPE positions (C<image_prompt>; C<set_mm> is the engine's override for the
next prefill, C<mm_rope_delta> its decode offset). Images need the vision tower's width to be the model's
(C<hidden_size>). The KV block store and the prefix reuse are not used for a sequence with image rows.

=item chat_template($m [, $name]), bos_id, eos_id, token_is_eog, vocab_size, hidden_size, n_ctx, n_past, reset,
prefill, decode_token, get_logits, last_prompt_stats, set_lm_head_q8, set_draft_model, set_draft_tokens,
set_prefill_batch, set_swa_ring, swa_ring, set_kv_type, last_error

As the C functions of the same name (C<inference_*>). C<get_logits> returns packed floats
(C<unpack 'f*'>).

=back

=head1 CONSTANTS

C<STOP_NONE STOP_EOG STOP_MAX_TOKENS STOP_STRING STOP_CALLBACK STOP_CONTEXT_FULL>: the stop reasons;
C<STOP_REPEAT> (6, not the C library's: a chat reply the loop guard ended).

=head1 SEE ALSO

L<ROCm::Inference::Store>, L<Minijinja>, L<rocm-inference-server> (an OpenAI-compatible server, with
L<Web::Route>); the C API (F<inference.h>) and the engine:
L<https://github.com/aardbeiplantje/purhie>.

=head1 AUTHOR

Tim Aerts E<lt>aardbeiplantje@gmail.comE<gt>

=head1 LICENSE

This is free and unencumbered software released into the public domain (the Unlicense): see the LICENSE file
or L<https://unlicense.org/>.

=cut

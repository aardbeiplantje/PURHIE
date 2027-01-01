package Web::Route;

use strict;
use warnings;

use Carp qw(croak);
use Exporter 'import';
use IO::Select;
use IO::Socket::UNIX;
use POSIX ();
use Socket qw(SOCK_STREAM MSG_PEEK MSG_DONTWAIT);
use Time::HiRes ();
use JSON::PP ();

our $VERSION = '0.01';

our @EXPORT    = qw(json text stream pull sse run);
our @EXPORT_OK = qw(dispatch pump defer);

# The route table: [method or undef for any, pattern, regex, [param names], handler, light (1 or 0)]
my @ROUTES;

# pump's entry while run runs (undef otherwise): see pump
our $PUMP;

my $JSON = JSON::PP->new->utf8->canonical->allow_nonref->allow_blessed->convert_blessed;
# Request bodies are read with JSON::XS when it is installed: JSON::PP goes through a string a character at a time (1.5 s
# for a picture of 2 MB, in which run's loop serves nobody), JSON::XS takes 3 ms. Both give the same data and booleans.
our $JSON_READER = eval { require JSON::XS; 1 } ? 'JSON::XS' : 'JSON::PP';
my $READ_JSON = $JSON_READER->new->utf8->allow_nonref;

my %REASON = (
    200 => 'OK', 201 => 'Created', 202 => 'Accepted', 204 => 'No Content', 301 => 'Moved Permanently',
    302 => 'Found', 304 => 'Not Modified', 400 => 'Bad Request', 401 => 'Unauthorized', 403 => 'Forbidden',
    404 => 'Not Found', 405 => 'Method Not Allowed', 408 => 'Request Timeout', 409 => 'Conflict',
    411 => 'Length Required', 413 => 'Content Too Large', 415 => 'Unsupported Media Type',
    422 => 'Unprocessable Content', 429 => 'Too Many Requests', 431 => 'Request Header Fields Too Large',
    500 => 'Internal Server Error', 501 => 'Not Implemented', 502 => 'Bad Gateway',
    503 => 'Service Unavailable', 504 => 'Gateway Timeout',
);

# Adds a route: $method undef for any method; :name in the pattern matches one path segment, *name the rest
# of the path, both land in $req->{params}. light => 1: the route may answer while a handler works (see pump).
sub _add {
    my ($method, $pattern, $handler, %opt) = @_;
    croak "Web::Route: a route needs a pattern starting with / and a code reference"
        unless defined $pattern && $pattern =~ m{^/} && ref $handler eq 'CODE';
    my @names;
    my $re = join '', map {
        /^:(\w+)\z/ ? do { push @names, $1; '([^/]+)' }
      : /^\*(\w+)\z/ ? do { push @names, $1; '(.*)' }
      : quotemeta
    } split m{(:\w+|\*\w+)}, $pattern;
    push @ROUTES, [ defined $method ? uc $method : undef, $pattern, qr/\A$re\z/, \@names, $handler, $opt{light} ? 1 : 0 ];
    return;
}

# Is the route that answers $req light? (the first route of its method and path: as dispatch finds it)
sub _light {
    my ($req) = @_;
    for my $r (@ROUTES) {
        my @m = $req->{path} =~ $r->[2] or next;
        next if defined $r->[0] && $r->[0] ne $req->{method};
        return $r->[5];
    }
    return 0;
}

# pump(): one pass over the sockets, for a handler that works a long time (a server's generation: its token
# callbacks, its prefill's progress). run is serving meanwhile: a waiting connection is taken and its request
# read; a request for a light route is answered now (its handler must only read what the running handler is not
# changing); any other is held, and run serves it after the handler returns, in order. Returns 1 when it took a
# connection; 0 when none waited, or when no run is serving (then it does nothing). Cheap: a pass at most every
# 20 ms, whatever the calls.
sub pump {
    return $PUMP ? $PUMP->() : 0;
}

# The route declarations live in the route:: package, called by their full name, so nothing is exported
# that could clash (get, any, delete): route::get '/path' => sub { ... }. Assigned to globs, as subs named
# delete in a package would be ambiguous with the builtin inside it.
{
    no strict 'refs';
    for my $m (qw(get post put patch delete head options)) {
        my $method = uc $m;
        *{"route::$m"} = sub { _add($method, @_) };
    }
    *{'route::any'}   = sub { _add(undef, @_) };
    *{'route::add'}   = \&_add;
    *{'route::list'}  = sub { map { [ $_->[0] // '*', $_->[1] ] } @ROUTES };
    *{'route::clear'} = sub { @ROUTES = () };
}

# Responses: [status, [headers], body], body a string, an array of strings or a sub that streams
sub json {
    my ($data, $status, @headers) = @_;
    return [ $status // 200, [ 'Content-Type' => 'application/json', @headers ], $JSON->encode($data) ];
}

sub text {
    my ($text, $status, @headers) = @_;
    return [ $status // 200, [ 'Content-Type' => 'text/plain; charset=utf-8', @headers ], $text ];
}

# stream($status, [headers], sub { my ($write) = @_; ... }): $write->($text) sends a piece right away and
# returns false once the client is gone
sub stream {
    my ($status, $headers, $code) = @_;
    croak "Web::Route::stream: needs a code reference" unless ref $code eq 'CODE';
    return [ $status // 200, $headers // [ 'Content-Type' => 'application/octet-stream' ], $code ];
}

# pull($status, [headers], sub { ... }, on_close => sub { ... }): a body the server pulls without waiting for it,
# serving other connections meanwhile (run's loop): the sub returns the next piece, '' when there is nothing yet,
# undef at the end. on_close (optional) is called once when the client goes away before the end. With run's
# tick => sub { ... } called once per round, many responses make progress together. chunked => 1: the body is sent
# with Transfer-Encoding: chunked, each piece a chunk and the end the zero-length chunk, so a body cut short (the
# handler dies, the server stops) is seen by the client as incomplete.
sub pull {
    my ($status, $headers, $code, %o) = @_;
    croak "Web::Route::pull: needs a code reference" unless ref $code eq 'CODE';
    return [ $status // 200, $headers // [ 'Content-Type' => 'application/octet-stream' ],
             bless({ code => $code, on_close => $o{on_close}, chunked => $o{chunked} ? 1 : 0 }, 'Web::Route::Pull') ];
}

# sse($data, %fields): one server-sent event; $data a string or a structure (sent as JSON), fields event / id /
# retry
sub sse {
    my ($data, %f) = @_;
    $data = $JSON->encode($data) if ref $data;
    utf8::encode($data) if utf8::is_utf8($data);
    my $ev = '';
    $ev .= "$_: $f{$_}\n" for grep { defined $f{$_} } qw(event id retry);
    $ev .= "data: $_\n" for split /\n/, $data, -1;
    return "$ev\n";
}

# The handler's return value as [status, [headers], body]: a response as is, a hash (or an array of non-
# responses) as JSON, anything else as text
sub _response {
    my ($r) = @_;
    return [ 204, [], '' ] unless defined $r;
    return $r if ref $r eq 'Web::Route::Defer';
    return $r if ref $r eq 'ARRAY' && @$r == 3 && $r->[0] =~ /^\d{3}\z/ && ref $r->[1] eq 'ARRAY';
    return json($r) if ref $r eq 'HASH' || ref $r eq 'ARRAY';
    return text("$r");
}

# defer(): a route's answer when it cannot answer yet (a device busy with a job): the request waits, in order, and run calls
# its route again, one a round, while the loop serves the rest
sub defer { return bless {}, 'Web::Route::Defer' }

# dispatch(\%req): the response to a parsed request (also for tests without a socket)
sub dispatch {
    my ($req) = @_;
    my ($method, $path) = ($req->{method}, $req->{path});
    my $head = $method eq 'HEAD';
    my %allow;
    for my $r (@ROUTES) {
        my @m = $path =~ $r->[2] or next;
        my $want = $r->[0];
        if (defined $want && $want ne $method && !($head && $want eq 'GET')) {
            $allow{$want} = 1;
            next;
        }
        my %p;
        @p{ @{ $r->[3] } } = map { _unescape($_) } @m;
        $req->{params} = \%p;
        my $res = eval { _response($r->[4]->($req)) };
        return $res if $res;
        my $err = $@ || 'unknown error';
        return $err if ref $err eq 'ARRAY';  # a handler may die with a response
        warn "Web::Route: $method $path: $err";
        return json({ error => 'internal server error' }, 500);
    }
    if (%allow) {
        $allow{HEAD} = 1 if $allow{GET};
        return json({ error => 'method not allowed' }, 405, Allow => join ', ', sort keys %allow);
    }
    return json({ error => 'not found' }, 404);
}

sub _unescape {
    my ($s) = @_;
    $s =~ s/%([0-9A-Fa-f]{2})/chr hex $1/ge;
    utf8::decode($s);
    return $s;
}

# The query string as a hash: a repeated key gives an array
sub _args {
    my ($q) = @_;
    my %a;
    for (split /[&;]/, $q // '') {
        next unless length;
        my ($k, $v) = map { tr/+/ /r } split /=/, $_, 2;
        ($k, $v) = (_unescape($k), _unescape($v // ''));
        if (exists $a{$k}) { $a{$k} = [ ref $a{$k} ? @{ $a{$k} } : $a{$k}, $v ] } else { $a{$k} = $v }
    }
    return \%a;
}

# Reads one request from $c: (\%req) or (undef, $status, $message)
sub _read_request {
    my ($c, $o) = @_;
    my $sel = IO::Select->new($c);
    my $buf = '';
    # more bytes: (1), or (undef, $status, $message) on a timeout or an early end
    my $read = sub {
        return (undef, 408, 'request timeout') unless $sel->can_read($o->{timeout});
        return sysread($c, $buf, 65536, length $buf) ? 1 : (undef, length $buf ? 400 : 0, 'incomplete request');
    };
    my $end;
    until (($end = index($buf, "\r\n\r\n")) >= 0) {
        return (undef, 431, 'request header too large') if length $buf > $o->{max_header};
        my @r = $read->();
        return @r unless $r[0];
    }
    my ($line, @lines) = split /\r\n/, substr($buf, 0, $end);
    substr($buf, 0, $end + 4, '');
    my ($method, $target, $proto) = $line =~ m{^([A-Z]+) (\S+) (HTTP/1\.[01])\z}
        or return (undef, 400, 'bad request line');
    my %h;
    for (@lines) {
        my ($k, $v) = /^([^:\s]+):\s*(.*?)\s*\z/ or return (undef, 400, 'bad header');
        $k = lc $k;
        $h{$k} = exists $h{$k} ? "$h{$k}, $v" : $v;
    }
    return (undef, 501, 'chunked request bodies are not supported (nginx: proxy_request_buffering on)')
        if ($h{'transfer-encoding'} // '') =~ /chunked/i;
    my $len = $h{'content-length'} // 0;
    return (undef, 400, 'bad content-length') unless $len =~ /^\d+\z/;
    return (undef, 413, 'request body too large') if $len > $o->{max_body};
    while (length $buf < $len) {
        my @r = $read->();
        return @r unless $r[0];
    }
    my ($path, $query) = split /\?/, $target, 2;
    my %req = (method => $method, path => $path, query => $query // '', protocol => $proto, headers => \%h,
               body => substr($buf, 0, $len), remote => $h{'x-real-ip'} // $h{'x-forwarded-for'});
    $req{args} = _args($req{query});
    if (length $req{body} && ($h{'content-type'} // '') =~ m{^application/(?:[\w.+-]+\+)?json}i) {
        $req{json} = eval { $READ_JSON->decode($req{body}) };
        return (undef, 400, 'invalid JSON body') if $@;
    }
    return (\%req);
}

# Has the client closed its end? The request is read whole, so a readable socket with nothing to peek at is
# its end (bytes past the request, a pipelined one, are not: they stay for the reader)
sub _peer_closed {
    my ($c) = @_;
    return 0 unless IO::Select->new($c)->can_read(0);
    my $got = recv($c, my $peek, 1, MSG_PEEK | MSG_DONTWAIT);
    return 1 unless defined $got;  # an error (ECONNRESET): gone
    return length($peek) ? 0 : 1;
}

# Writes all of $data, false when the client is gone
sub _send {
    my ($c, $data) = @_;
    utf8::encode($data) if utf8::is_utf8($data);
    my $off = 0;
    while ($off < length $data) {
        my $n = syswrite($c, $data, length($data) - $off, $off);
        return 0 unless $n;
        $off += $n;
    }
    return 1;
}

sub _respond {
    my ($c, $req, $res) = @_;
    my ($status, $headers, $body) = @$res;
    my @h = @$headers;
    my %has = map { lc $h[ 2 * $_ ] => 1 } 0 .. $#h / 2;
    my $head = "HTTP/1.1 $status " . ($REASON{$status} // 'Unknown') . "\r\n";
    my $pulled = ref $body eq 'Web::Route::Pull';
    my $streaming = ref $body eq 'CODE' || $pulled;
    if ($streaming) {
        # no length: the end of the connection ends the body; nginx must not buffer an event stream
        push @h, 'X-Accel-Buffering' => 'no', 'Cache-Control' => 'no-cache'
            if !$has{'x-accel-buffering'} && grep { /^text\/event-stream/i } @h[ map { 2 * $_ + 1 } 0 .. $#h / 2 ];
        push @h, 'Transfer-Encoding' => 'chunked' if $pulled && $body->{chunked};
    } else {
        $body = join '', @$body if ref $body eq 'ARRAY';
        $body //= '';
        utf8::encode($body) if utf8::is_utf8($body);
        push @h, 'Content-Length' => length $body unless $has{'content-length'} || $status == 204 || $status == 304;
    }
    push @h, Connection => 'close';
    for (my $i = 0; $i < @h; $i += 2) {
        (my $v = $h[ $i + 1 ]) =~ s/[\r\n]//g;
        $head .= "$h[$i]: $v\r\n";
    }
    _send($c, "$head\r\n") or return;
    return if $req && $req->{method} eq 'HEAD';
    return 1 if $pulled;  # run's loop pulls the body
    if ($streaming) {
        my $ok = 1;
        eval { $body->(sub { $ok &&= _send($c, $_[0] // '') }); 1 }
            or warn "Web::Route: $req->{method} $req->{path}: stream: $@";
    } else {
        _send($c, $body);
    }
}

# The socket to listen on: a path (unix socket, default) or host:port
sub _listen {
    my ($o) = @_;
    my $l = $o->{listen} // croak "Web::Route::run: listen => '/path/to.sock' or 'host:port'";
    if ($l =~ m{^(?:\[([^\]]+)\]|([^/:]+)):(\d+)\z}) {
        require IO::Socket::IP;
        return IO::Socket::IP->new(LocalHost => $1 // $2, LocalPort => $3, Listen => $o->{backlog},
                                   ReuseAddr => 1, Type => SOCK_STREAM)
            // croak "Web::Route::run: cannot listen on $l: $@";
    }
    unlink $l if -S $l;
    my $s = IO::Socket::UNIX->new(Local => $l, Listen => $o->{backlog}, Type => SOCK_STREAM)
        // croak "Web::Route::run: cannot listen on $l: $!";
    chmod $o->{mode}, $l or croak "Web::Route::run: chmod $l: $!" if defined $o->{mode};
    return $s;
}

# run(listen => $socket, %options): serves the routes until SIGINT / SIGTERM. A request is read and dispatched as it
# comes; a pull response stays open and is served by the loop together with the others (non-blocking writes), with
# tick => sub { ... } called once per round (true: it did work, so do not wait for the sockets); with no pull open, a round
# waits for a request at most tick_every seconds (1), so the tick runs on its own while the server is idle. wake => sub
# { handles } (the program's own, a child's pipe say): one that turns readable ends a round's wait.
sub run {
    my %o = (backlog => 128, timeout => 30, max_header => 65536, max_body => 16 << 20, log => 0,
                max_pending => 1 << 20, stall => 30, tick_every => 1, @_);
    my $srv = _listen(\%o);
    my $stop = 0;
    local $SIG{PIPE} = 'IGNORE';
    local $SIG{INT} = local $SIG{TERM} = sub { $stop = 1 };
    # SIGINT / SIGTERM that the caller holds blocked are taken only while the loop waits on the sockets: a program whose
    # libraries start threads blocks them before it starts any, so that every thread inherits the block and none but
    # this one runs the handler (Perl's handler on a thread Perl did not start crashes the process)
    my $taken = do {
        my $mask = POSIX::SigSet->new;
        POSIX::sigprocmask(POSIX::SIG_BLOCK(), POSIX::SigSet->new, $mask);  # (only reads the mask)
        my @s = grep { $mask->ismember($_) } POSIX::SIGINT(), POSIX::SIGTERM();
        @s ? POSIX::SigSet->new(@s) : undef;
    };
    $o{on_start}->($srv) if $o{on_start};
    my @live;  # open pull responses: { c, req, pull, out, done, t0, status }
    my @held;  # [c, req, t0]: requests pump read that are not for a light route; served by the loop, in order
    my $log = sub {  # log: true = a line on STDERR; a code ref is called with (request, status, ms) instead
        my ($req, $status, $t0) = @_;
        return unless $o{log};
        my $ms = 1000 * (Time::HiRes::time() - $t0);
        return $o{log}->($req, $status, $ms) if ref $o{log} eq 'CODE';
        printf STDERR "%s %s %s %d %.0f ms\n", scalar localtime, $req ? ($req->{method}, $req->{path}) : ('-', '-'),
            $status, $ms;
    };
    my $close = sub {  # gone: the client left before the end
        my ($l, $gone) = @_;
        if ($gone && $l->{pull}{on_close}) { eval { $l->{pull}{on_close}->(); 1 } or warn "Web::Route: on_close: $@" }
        close $l->{c};
        $log->($l->{req}, $l->{status}, $l->{t0});
    };
    # a request read (here, or held by pump) is dispatched and answered: a pull response stays open in @live
    my $serve = sub {
        my ($c, $req, $status, $msg, $t0) = @_;
        if ($req) {
            $req->{accepted} = $t0;  # when the loop read it: after the requests before it, so it shows a busy server
            $req->{client_gone} = sub { _peer_closed($c) };
        }
        my $res = $req ? dispatch($req) : $status ? json({ error => $msg }, $status) : undef;
        if (ref $res eq 'Web::Route::Defer') {  # not yet: held again, in order (the connection stays open)
            push @held, [ $c, $req, $t0 ];
            return 1;
        }
        if ($res && ref $res->[2] eq 'Web::Route::Pull') {
            if (_respond($c, $req, $res) && $req->{method} ne 'HEAD') {
                $c->blocking(0);
                push @live, { c => $c, req => $req, pull => $res->[2], out => '', t0 => $t0, status => $res->[0] };
                return;
            }
            $res->[2]{on_close}->() if $res->[2]{on_close};
        } elsif ($res) {
            _respond($c, $req, $res);
        }
        close $c;
        $log->($req, $res->[0], $t0) if $res;
        return;
    };
    # pump: a pass for a handler that works long (see pump). Throttled: at most one pass per 20 ms.
    my $next_pass = 0;
    local $PUMP = sub {
        my $now = Time::HiRes::time();
        return 0 if $now < $next_pass;
        $next_pass = $now + 0.02;
        return 0 unless IO::Select->new($srv)->can_read(0);
        my $c = $srv->accept or return 0;
        my $t0 = Time::HiRes::time();
        my ($req, $status, $msg) = _read_request($c, { %o, timeout => 1 });  # (a slow client holds the handler 1 s at most)
        if ($req && !_light($req)) { push @held, [ $c, $req, $t0 ]; return 1 }
        $serve->($c, $req, $status, $msg, $t0);
        return 1;
    };
    while (!$stop) {
        # the tick: once per round, whether or not a pull is open
        my $busy = $o{tick} ? eval { $o{tick}->() } // do { warn "Web::Route: tick: $@" if $@; 0 } : 0;
        # a held request goes first, one a round (the open responses go on between them); it does not wait on the sockets
        if (@held) {
            my ($c, $req, $t0) = @{ shift @held };
            $busy = 1 unless $serve->($c, $req, undef, undef, $t0);  # (a deferred one waits: no busy round for it)
        }
        # new connections: wait for one while nothing is open (at most tick_every seconds when there is a tick), else
        # only take what is waiting
        my $sel = IO::Select->new($srv, map { $_->{c} } @live);
        # the program's own handles (a child's pipe, say): one that turns readable ends the wait, so the next round's tick
        # sees it at once; the program reads them, the loop does not
        my @wake = $o{wake} ? grep { defined } eval { $o{wake}->() } : ();
        warn "Web::Route: wake: $@" if $@;
        $sel->add(@wake);
        my $wait = @live || $o{tick} || @held ? ($busy ? 0 : @live ? 0.005 : $o{tick_every}) : undef;  # undef: a connection
        POSIX::sigprocmask(POSIX::SIG_UNBLOCK(), $taken) if $taken;  # (a held stop signal runs its handler here)
        my @ready = $stop ? () : defined $wait || $taken ? $sel->can_read($wait) : ($srv);
        POSIX::sigprocmask(POSIX::SIG_BLOCK(), $taken) if $taken;
        last if $stop;
        for my $r (@ready) {
            if ($r == $srv) {
                my $c = $srv->accept or next;  # (a signal ends the wait)
                my $t0 = Time::HiRes::time();
                my ($req, $status, $msg) = _read_request($c, \%o);
                $serve->($c, $req, $status, $msg, $t0);
            } else {  # an open response's client: readable means it closed (or sent more, which is ignored)
                my ($l) = grep { $_->{c} == $r } @live or next;  # (else a wake handle: the program's to read)
                my $n = sysread($r, my $junk, 4096);
                $l->{gone} = 1 if defined $n && $n == 0;
            }
        }
        my $now = Time::HiRes::time();
        for my $l (@live) {
            next if $l->{gone};
            $l->{progress} //= $now;
            if (!$l->{done}) {
                my $piece = eval { $l->{pull}{code}->() };
                if ($@) {
                    warn "Web::Route: $l->{req}{method} $l->{req}{path}: pull: $@";
                    $l->{done} = 1;
                } elsif (!defined $piece) {
                    $l->{done} = 1;
                    $l->{out} .= "0\r\n\r\n" if $l->{pull}{chunked};  # the end of a chunked body
                } else {
                    # a reference to a string is the last piece: the body ends with it, in this round
                    if (ref $piece eq 'SCALAR') { $piece = $$piece; $l->{done} = 1 }
                    utf8::encode($piece) if utf8::is_utf8($piece);
                    if ($l->{pull}{chunked}) {  # one chunk of the piece's bytes (none for an empty piece: that would end it)
                        $piece = sprintf("%x\r\n", length $piece) . $piece . "\r\n" if length $piece;
                        $piece .= "0\r\n\r\n" if $l->{done};
                    }
                    $l->{out} .= $piece;
                }
            }
            while (length $l->{out}) {
                my $n = syswrite($l->{c}, $l->{out});
                if (defined $n) { substr($l->{out}, 0, $n, ''); $l->{progress} = $now; next }
                $l->{gone} = 1 unless $!{EAGAIN} || $!{EWOULDBLOCK};
                last;
            }
            # a client that takes no bytes: output past max_pending, or none taken for stall seconds, is closed off
            if (!length $l->{out}) { $l->{progress} = $now }
            elsif (length $l->{out} > $o{max_pending} || $now - $l->{progress} > $o{stall}) {
                printf STDERR "%s stalled: %d bytes pending, closed\n", scalar localtime, length $l->{out} if $o{log};
                $l->{gone} = 1;
            }
        }
        @live = grep {
            my $end = $_->{gone} || ($_->{done} && !length $_->{out});
            $close->($_, $_->{gone} && !$_->{done}) if $end;
            !$end
        } @live;
    }
    for my $l (@live) {  # stopped: what is pending goes out (briefly), then the connections close
        $l->{c}->blocking(1);
        _send($l->{c}, $l->{out}) if length $l->{out};
        $close->($l, !$l->{done});
    }
    close $_->[0] for @held;  # (held while a handler worked: not served now)
    close $srv;
    unlink $o{listen} if $o{listen} =~ m{/} && -S $o{listen};
    return;
}

1;

__END__

=head1 NAME

Web::Route - Flask-like routes and a small HTTP server for behind nginx, in plain Perl

=head1 SYNOPSIS

    use Web::Route;

    route::get '/health' => sub { { ok => 1 } };              # a hash: JSON
    route::get '/hello/:name' => sub {
        my ($req) = @_;
        "Hello, $req->{params}{name}!";                       # a string: text
    };
    route::post '/echo' => sub {
        my ($req) = @_;
        json({ got => $req->{json}, args => $req->{args} }, 201);
    };
    route::delete '/items/:id' => sub { undef };              # undef: 204
    route::get '/events' => sub {
        stream(200, ['Content-Type' => 'text/event-stream'], sub {
            my ($write) = @_;
            for my $n (1 .. 3) {
                $write->(sse({ n => $n })) or return;         # false: the client is gone
            }
            $write->(sse('[DONE]'));
        });
    };

    run(listen => '/run/app/app.sock', mode => 0660);

and in nginx:

    upstream app { server unix:/run/app/app.sock; }
    server {
        location / {
            proxy_pass http://app;
            proxy_http_version 1.1;
            proxy_buffering off;                              # stream responses as they come
            proxy_read_timeout 600s;
        }
    }

=head1 DESCRIPTION

Routes are declared with plain functions in the C<route::> package, requests are plain hashes and responses
plain arrays: no objects, no dependencies beyond core Perl. The route functions are called by their full name
(C<route::get>), so C<use Web::Route> exports nothing that clashes with other modules' C<get> or C<any>; it
exports the response helpers C<json>, C<text>, C<stream>, C<sse> and C<run>. The server behind them is deliberately small: it listens on a unix socket (or
C<host:port>), serves one request at a time and closes the connection after each, and leaves the hard work to
nginx in front of it: TLS, keep-alive, slow clients, limits, access control, static files. That suits a
process that holds one expensive resource (a model on a GPU, say) and does one thing at a time; requests that
arrive meanwhile wait in the socket's backlog.

=head2 Routes

=over

=item route::get / route::post / route::put / route::patch / route::delete / route::head / route::options / route::any ($pattern => sub { my ($req) = @_; ... })

=item route::add($method, $pattern, $handler)

Add a route (C<route::any> and C<route::add> with an undef method: any method). In C<$pattern>, C<:name> matches one path segment and C<*name> the rest of the path, both
URL-decoded into C<< $req->{params} >>. Routes are tried in the order they were added; a C<GET> route also
answers C<HEAD>. A path that matches a route of another method gets 405 with an C<Allow> header, no match 404.
A route given C<light => 1> (C<< route::get '/status' => sub {...}, light => 1 >>) may be answered while a handler
works (see C<pump>): its handler must only read, what the running handler does not change.

=item route::list(), route::clear()

The table as C<[method, pattern]> pairs (C<*> for any method) / empty it.

=back

=head2 Requests

The handler gets a hash: C<method>, C<path> (as sent), C<query> (the raw query string), C<args> (the query
decoded: a key given more than once becomes an array reference), C<params> (from the pattern), C<headers>
(names lower-cased; repeated headers joined with C<, >), C<body> (the raw bytes), C<json> (the body decoded,
for a JSON content type, read by L<JSON::XS> when it is installed, else by L<JSON::PP>, which needs seconds for
a body of megabytes: C<$Web::Route::JSON_READER> names the one in use; invalid JSON gets 400 before the handler
runs), C<protocol> and C<remote> (nginx's C<X-Real-IP> or C<X-Forwarded-For>). From C<run>, also C<accepted> (when the loop read the request) and
C<client_gone>: a code reference, true once the client has closed its end, so a long handler that writes nothing
(a plain JSON reply) can stop early. It does not block; nginx closes its upstream connection when its client
leaves (unless C<proxy_ignore_client_abort>).

=head2 Responses

A handler returns C<[$status, [@headers], $body]>, or something that becomes one: a hash or an array (of
other things than a response) becomes JSON, undef 204, anything else text. C<$body> is a string, an array of
strings or a code reference, which streams. Character strings are sent as UTF-8. A handler may also
C<die> with a response; any other C<die> gives a 500 (the message goes to STDERR, not to the client).

=over

=item json($data [, $status, @headers])

=item text($string [, $status, @headers])

=item stream($status, [@headers], sub { my ($write) = @_; ... })

C<< $write->($text) >> sends a piece at once and returns false once the client is gone. The response has no
length: closing the connection ends it. For C<text/event-stream>, C<X-Accel-Buffering: no> and
C<Cache-Control: no-cache> are added, so nginx passes events on as they come even with buffering on.

=item pull($status, [@headers], sub { ... }, on_close => sub { ... })

A body the server pulls without waiting for it: C<run> keeps the connection open and calls the sub again each
round, serving other connections in between, until it returns C<undef>. It returns the next piece, or C<''> when
there is nothing yet; a reference to a string (C<\$last>) is the last piece, sent and ended in the same round (no
extra round for the end). C<on_close> (optional) is called once if the client leaves first. Many such responses make
progress together, typically fed by C<run>'s C<tick> (e.g. an inference server stepping one token of every open
conversation per round). Writes are non-blocking; headers as for C<stream>. C<chunked => 1>: the body goes with
C<Transfer-Encoding: chunked>, each piece a chunk, and the zero-length chunk ends it; a body that stops short (the
handler dies, the server stops) has no end, so the client sees it as incomplete. A piece is sent whole, so a large one
(over C<max_pending>) closes the response: send large bodies in slices.

=item sse($data, %fields)

One server-sent event as text: C<$data> a string or a structure (sent as JSON), fields C<event>, C<id>,
C<retry>.

=back

=head2 Serving

=over

=item run(listen => $where, %options)

Serve until SIGINT or SIGTERM (after the current request). A program whose libraries start threads of their own
(a GPU runtime's) blocks both before it loads them (C<POSIX::sigprocmask>), so that each thread inherits the
block: C<run> then takes them only while it waits on the sockets, on its own thread (Perl's signal handler run by a
thread Perl did not start crashes the process), and returns with them blocked as they were. C<$where> is a socket path (an old socket file is
replaced, and removed at the end) or C<host:port>. Options: C<mode> (the socket file's permissions, e.g.
C<0660> for a group nginx is in), C<backlog> (128), C<timeout> (seconds to wait for a request's bytes, 30),
C<max_header> (64 KB), C<max_body> (16 MB; 413 above), C<max_pending> (1 MB) and C<stall> (30 s): a pull response whose client takes no bytes (more than max_pending unsent, or none taken for stall seconds while output is pending) is closed off as if the client had left, so on_close runs. C<log> (a line per request on STDERR), C<on_start>
(called with the listening socket), C<tick> (called once per round, with or without an open C<pull> response; returning
true means it did work, so the loop does not wait on the sockets; with none open, a round waits at most C<tick_every>
seconds (1) for a request) and C<wake> (called once per round, returns handles of the program's own, a child's pipe say:
one that turns readable ends that round's wait, so the next C<tick> sees it at once instead of after C<tick_every>; the
loop never reads them, so the tick must, or close them, or the rounds go on without waiting). Requests are read and dispatched one at a time
as they come; only C<pull> bodies are served concurrently. A handler that works long (a generation, token by
token) calls C<pump> to let the loop look at the sockets meanwhile. Request bodies come with a C<Content-Length>: nginx sends them so with
C<proxy_request_buffering on> (the default); a chunked request body gets 501.

=item pump()

One pass over the sockets, for a handler that works a long time (a handler dispatched under C<run>): a waiting
connection is taken and its request read (1 s at most for its bytes); a request for a C<light> route is answered
now, and any other is held: C<run> dispatches it after the handler returns, in order, one a round. Returns 1 when
it took a connection, 0 otherwise, and does nothing outside C<run>. A pass runs at most every 20 ms, so a handler
may call it for every token. No pull is driven and no C<tick> runs meanwhile (their work is not the handler's to
interleave).

=item defer()

A route's answer when it cannot answer yet (a device busy with a job, say): the request waits, in order, and C<run> calls its
route again, one a round, while the loop serves the other requests. Returns an object only C<run> understands.

=item dispatch(\%req)

The response to a request hash: what C<run> does after parsing, for tests without a socket.

=back

=head1 SEE ALSO

L<ROCm::Inference> (whose OpenAI-compatible server uses it), L<IO::Socket::UNIX>, L<JSON::PP>, L<JSON::XS>.

=head1 AUTHOR

Tim Aerts <aardbeiplantje@gmail.com>

=head1 LICENSE

The Unlicense: public domain. See L<https://unlicense.org/>.

=cut

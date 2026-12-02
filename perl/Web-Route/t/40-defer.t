use strict;
use warnings;
use Test::More;

use Web::Route;
use Web::Route qw(dispatch defer);

# defer(): a route that cannot answer yet gives the marker, which dispatch passes through; once the route answers, it does
my $busy = 1;
route::get '/gated' => sub { return defer() if $busy; 'answered' };

sub body { my ($res) = @_; ref $res->[2] ? join('', @{ $res->[2] }) : $res->[2] }

my $res = dispatch({ method => 'GET', path => '/gated', args => {} });
ok(ref $res && ref $res eq 'Web::Route::Defer', 'a deferred route gives the defer marker');

$busy = 0;
$res = dispatch({ method => 'GET', path => '/gated', args => {} });
is($res->[0], 200, 'the route answers once it stops deferring');
is(body($res), 'answered', 'with its body');

done_testing;

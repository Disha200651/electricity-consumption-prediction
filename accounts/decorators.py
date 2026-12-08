from functools import wraps
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied


def provider_required(view_func):
    """Allow access only to authenticated Energy Provider users."""

    @login_required
    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        if not getattr(request.user, 'is_provider', False):
            raise PermissionDenied("Provider role required to access this resource.")
        return view_func(request, *args, **kwargs)

    return _wrapped


def consumer_required(view_func):
    """Allow access only to authenticated Energy Consumer users."""

    @login_required
    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        if not getattr(request.user, 'is_consumer', False):
            raise PermissionDenied("Consumer role required to access this resource.")
        return view_func(request, *args, **kwargs)

    return _wrapped

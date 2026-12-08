from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.shortcuts import redirect, render
from django.views.decorators.http import require_http_methods
from .models import User


def get_role_redirect_url(user: User) -> str:
    """Return the landing dashboard URL for the user's role."""
    if getattr(user, 'is_provider', False):
        return 'provider_dashboard'
    return 'consumer_dashboard'


@require_http_methods(['GET', 'POST'])
def login_view(request):
    """Split-screen login page with role-based redirect."""
    if request.user.is_authenticated:
        return redirect(get_role_redirect_url(request.user))

    error_message = None
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            next_url = request.POST.get('next') or request.GET.get('next')
            if next_url and next_url.startswith('/'):
                if next_url.startswith('/provider/') and not user.is_provider:
                    return redirect(get_role_redirect_url(user))
                if next_url.startswith('/consumer/') and not user.is_consumer:
                    return redirect(get_role_redirect_url(user))
                return redirect(next_url)
            return redirect(get_role_redirect_url(user))
        error_message = 'Invalid username or password. Please check your credentials.'

    return render(
        request,
        'accounts/login.html',
        {
            'error_message': error_message,
            'next': request.GET.get('next', ''),
        },
    )


@require_http_methods(['GET', 'POST'])
def register_view(request):
    """Split-screen registration page creating role-scoped users."""
    if request.user.is_authenticated:
        return redirect(get_role_redirect_url(request.user))

    error_message = None
    form_data = {'username': '', 'email': '', 'role': User.ROLE_CONSUMER, 'organization_or_unit': ''}

    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        email = request.POST.get('email', '').strip()
        role = request.POST.get('role', User.ROLE_CONSUMER)
        organization_or_unit = request.POST.get('organization_or_unit', '').strip()
        password = request.POST.get('password', '')
        confirm_password = request.POST.get('confirm_password', '')

        form_data = {
            'username': username,
            'email': email,
            'role': role,
            'organization_or_unit': organization_or_unit,
        }

        if not username or not password:
            error_message = 'Username and password are required.'
        elif role not in (User.ROLE_PROVIDER, User.ROLE_CONSUMER):
            error_message = 'Invalid role selected.'
        elif password != confirm_password:
            error_message = 'Passwords do not match.'
        elif len(password) < 6:
            error_message = 'Password must be at least 6 characters long.'
        elif User.objects.filter(username=username).exists():
            error_message = 'That username is already taken.'
        else:
            user = User.objects.create_user(
                username=username,
                email=email,
                password=password,
                role=role,
                organization_or_unit=organization_or_unit,
            )
            login(request, user)
            messages.success(request, f'Welcome to VoltGuard AI, {user.username}!')
            return redirect(get_role_redirect_url(user))

    return render(
        request,
        'accounts/register.html',
        {
            'error_message': error_message,
            'form_data': form_data,
        },
    )


@require_http_methods(['GET', 'POST'])
def logout_view(request):
    """Log out the current user and redirect to login."""
    logout(request)
    return redirect('login')

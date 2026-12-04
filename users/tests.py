from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse


class RegisterTests(TestCase):
    def test_register_creates_user_and_logs_in(self):
        response = self.client.post(reverse('register'), {
            'username': 'newuser',
            'email': 'new@example.com',
            'password1': 'Str0ng-pass-99',
            'password2': 'Str0ng-pass-99',
        })
        self.assertRedirects(response, reverse('profile'))
        self.assertTrue(User.objects.filter(username='newuser').exists())

    def test_register_password_mismatch(self):
        response = self.client.post(reverse('register'), {
            'username': 'newuser',
            'email': 'new@example.com',
            'password1': 'Str0ng-pass-99',
            'password2': 'different',
        })
        self.assertEqual(response.status_code, 200)
        self.assertFalse(User.objects.filter(username='newuser').exists())


class LoginTests(TestCase):
    def setUp(self):
        User.objects.create_user('tester', 'tester@example.com', 'pass12345!')

    def test_login_success(self):
        response = self.client.post(reverse('login'), {'username': 'tester', 'password': 'pass12345!'})
        self.assertRedirects(response, '/')

    def test_login_wrong_password(self):
        response = self.client.post(reverse('login'), {'username': 'tester', 'password': 'nope'})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn('_auth_user_id', self.client.session)


class ProfileTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user('tester', 'tester@example.com', 'pass12345!')

    def test_profile_requires_login(self):
        response = self.client.get(reverse('profile'))
        self.assertEqual(response.status_code, 302)

    def test_profile_update(self):
        self.client.login(username='tester', password='pass12345!')
        response = self.client.post(reverse('profile'), {'username': 'tester', 'email': 'changed@example.com'})
        self.assertRedirects(response, reverse('profile'))
        self.user.refresh_from_db()
        self.assertEqual(self.user.email, 'changed@example.com')

    def test_home_page(self):
        self.assertEqual(self.client.get(reverse('home')).status_code, 200)

from io import StringIO
from datetime import timedelta

from django.contrib.auth.models import User
from django.core.management import call_command
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from .models import Movie, Theater, Seat, Booking


class MovieTestBase(TestCase):
    def setUp(self):
        self.movie = Movie.objects.create(
            name='Avengers', image='movies/avengers2.jpg', rating=8.5, cast='Robert Downey Jr.'
        )
        self.theater = Theater.objects.create(
            name='PVR', movie=self.movie, time=timezone.now() + timedelta(days=1)
        )
        self.seat1 = Seat.objects.create(theater=self.theater, seat_number='A1')
        self.seat2 = Seat.objects.create(theater=self.theater, seat_number='A2')
        self.user = User.objects.create_user('tester', 'tester@example.com', 'pass12345!')


class MovieListTests(MovieTestBase):
    def test_lists_movies(self):
        response = self.client.get(reverse('movie_list'))
        self.assertContains(response, 'Avengers')

    def test_search_finds_match(self):
        response = self.client.get(reverse('movie_list'), {'search': 'aveng'})
        self.assertContains(response, 'Avengers')

    def test_search_no_match(self):
        response = self.client.get(reverse('movie_list'), {'search': 'zzz'})
        self.assertNotContains(response, 'Avengers')

    def test_theater_list(self):
        response = self.client.get(reverse('theater_list', args=[self.movie.id]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'PVR')

    def test_theater_list_unknown_movie_404(self):
        response = self.client.get(reverse('theater_list', args=[999]))
        self.assertEqual(response.status_code, 404)


class BookSeatsTests(MovieTestBase):
    def setUp(self):
        super().setUp()
        self.url = reverse('book_seats', args=[self.theater.id])

    def test_login_required(self):
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 302)
        self.assertIn('/login/', response.url)

    def test_seat_page_loads(self):
        self.client.login(username='tester', password='pass12345!')
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)

    def test_book_one_seat(self):
        self.client.login(username='tester', password='pass12345!')
        response = self.client.post(self.url, {'seats': [self.seat1.id]})
        self.assertRedirects(response, reverse('profile'))
        self.seat1.refresh_from_db()
        self.assertTrue(self.seat1.is_booked)
        self.assertEqual(Booking.objects.filter(user=self.user).count(), 1)

    def test_no_seat_selected_shows_error(self):
        self.client.login(username='tester', password='pass12345!')
        response = self.client.post(self.url, {})
        self.assertContains(response, 'No seat selected')
        self.assertEqual(Booking.objects.count(), 0)

    def test_cannot_book_taken_seat(self):
        other = User.objects.create_user('other', password='pass12345!')
        Booking.objects.create(user=other, seat=self.seat1, movie=self.movie, theater=self.theater)
        self.seat1.is_booked = True
        self.seat1.save()

        self.client.login(username='tester', password='pass12345!')
        response = self.client.post(self.url, {'seats': [self.seat1.id]})
        self.assertContains(response, 'already booked')
        self.assertEqual(Booking.objects.count(), 1)
        self.assertEqual(Booking.objects.get().user, other)

    def test_seat_from_other_theater_rejected(self):
        other_theater = Theater.objects.create(name='INOX', movie=self.movie, time=timezone.now())
        stray = Seat.objects.create(theater=other_theater, seat_number='B1')
        self.client.login(username='tester', password='pass12345!')
        response = self.client.post(self.url, {'seats': [stray.id]})
        self.assertEqual(response.status_code, 404)


class SeedCommandTests(TestCase):
    def test_seed_creates_data(self):
        call_command('seed', stdout=StringIO())
        self.assertEqual(Movie.objects.count(), 3)
        self.assertEqual(Theater.objects.count(), 9)
        self.assertEqual(Seat.objects.count(), 9 * 24)

    def test_seed_twice_does_not_duplicate(self):
        call_command('seed', stdout=StringIO())
        call_command('seed', stdout=StringIO())
        self.assertEqual(Movie.objects.count(), 3)
        self.assertEqual(Seat.objects.count(), 9 * 24)

    def test_demo_user_is_optional(self):
        call_command('seed', stdout=StringIO())
        self.assertFalse(User.objects.filter(username='demo').exists())
        call_command('seed', '--demo-user', stdout=StringIO())
        self.assertTrue(User.objects.get(username='demo').check_password('demo12345'))

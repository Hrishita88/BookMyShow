from datetime import timedelta

from django.contrib.auth.models import User
from django.core.management.base import BaseCommand
from django.utils import timezone

from movies.models import Movie, Theater, Seat

# poster files already in media/movies/
MOVIES = [
    {
        'name': 'Avengers',
        'image': 'movies/avengers2.jpg',
        'rating': 8.4,
        'cast': 'Robert Downey Jr., Chris Evans, Scarlett Johansson',
        'description': 'Earth\'s mightiest heroes team up to stop an alien invasion.',
    },
    {
        'name': 'Stree 2',
        'image': 'movies/474219a925254885b6326de776ba142d_original1.jpg',
        'rating': 7.6,
        'cast': 'Shraddha Kapoor, Rajkummar Rao',
        'description': 'The town of Chanderi faces a new supernatural threat.',
    },
    {
        'name': 'Pushpa 2',
        'image': 'movies/Allu-Arjun-Pushpa-2-First-Look-HD-Poster1.jpg',
        'rating': 7.9,
        'cast': 'Allu Arjun, Rashmika Mandanna',
        'description': 'Pushpa Raj continues his rise in the red sandalwood trade.',
    },
]

THEATERS = ['PVR Cinemas', 'INOX', 'Cinepolis']
SEAT_ROWS = 'ABCD'
SEATS_PER_ROW = 6


class Command(BaseCommand):
    help = 'Add sample movies, theaters and seats so the site has something to show.'

    def add_arguments(self, parser):
        parser.add_argument(
            '--demo-user', action='store_true',
            help='also create a demo user (demo / demo12345), for local use only',
        )

    def handle(self, *args, **options):
        now = timezone.now().replace(minute=0, second=0, microsecond=0)
        for m in MOVIES:
            movie, _ = Movie.objects.get_or_create(name=m['name'], defaults=m)
            for i, theater_name in enumerate(THEATERS):
                theater, created = Theater.objects.get_or_create(
                    name=theater_name, movie=movie,
                    defaults={'time': now + timedelta(days=1, hours=3 * i)},
                )
                if created:
                    for row in SEAT_ROWS:
                        for n in range(1, SEATS_PER_ROW + 1):
                            Seat.objects.create(theater=theater, seat_number=f'{row}{n}')

        if options['demo_user']:
            if not User.objects.filter(username='demo').exists():
                User.objects.create_user('demo', 'demo@example.com', 'demo12345')
                self.stdout.write('Created demo user: demo / demo12345')

        self.stdout.write(self.style.SUCCESS(
            f'{Movie.objects.count()} movies, {Theater.objects.count()} theaters, {Seat.objects.count()} seats'
        ))

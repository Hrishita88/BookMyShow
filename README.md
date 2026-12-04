# BookMyShow (Django)

A movie ticket booking website built with Django. Users can browse movies, pick a theater and showtime, and book seats.

## Features

- Browse movies and search by name
- See the theaters and showtimes for a movie
- Pick seats and book them (login required); booked seats show as sold
- Register, log in, log out, and edit your profile
- Profile page lists your bookings
- Change password while logged in
- Movies, theaters and seats are managed from the Django admin

## Tech stack

Django 5.2, SQLite for local development, PostgreSQL in production (via `dj-database-url`), deployed on Vercel.

## Run locally

```bash
git clone https://github.com/Hrishita88/BookMyShow.git
cd BookMyShow
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python manage.py migrate
python manage.py seed --demo-user       # sample movies, theaters, seats + a demo login
DEBUG=True python manage.py runserver   # PowerShell: $env:DEBUG="True"; python manage.py runserver
```

Open http://127.0.0.1:8000/ and log in with `demo` / `demo12345` to try a booking. The demo user is for local use only, so don't create it on a public deployment (run `seed` without `--demo-user` there). To manage data yourself, run `python manage.py createsuperuser` and use `/admin/`. `seed` can be run again safely; it won't create duplicates.

## Configuration

Settings are read from environment variables:

| Variable | Purpose | Default |
|---|---|---|
| `SECRET_KEY` | Django secret key | insecure dev key (set your own in production) |
| `DEBUG` | `True` enables debug mode | `False` |
| `ALLOWED_HOSTS` | comma separated hosts | `localhost,127.0.0.1,.vercel.app` |
| `DATABASE_URL` | Postgres connection string | local `db.sqlite3` |

## Tests

```bash
python manage.py test
```

21 tests cover movie listing and search, theater pages, seat booking (login required, double-booking, seats from another theater), registration, login, profile update and the seed command. They also run on every push through GitHub Actions.

## Known limitations

- Booking has no payment step and no seat hold timer.
- Password reset emails are printed to the console (`EMAIL_BACKEND` is the console backend), not actually sent.
- Uploaded posters are stored on the local filesystem, which does not persist on Vercel.

## License

MIT

// A heater controller tuned through a long simulation. The loss runs a room for a whole day in
// one-minute steps, so its derivative goes through 1440 iterations per room, and `@checkpoint`
// on the simulation keeps the memory of that to a few dozen of them.
//
// Combines `@checkpoint` with a `@grad` method and a `wrt:` field, a trait with one impl per
// kind of weather, an enum carried through the loop, `match`, and a `Vec` of rooms.

const MINUTES: i32 = 1440

trait Weather {
    func outside(&self, minute: i32) -> f32
}

struct Steady { degrees: f32 }

struct Night { warm: f32, cold: f32 }

impl Weather for Steady {
    func outside(&self, minute: i32) -> f32 { self.degrees }
}

impl Weather for Night {
    func outside(&self, minute: i32) -> f32 {
        if minute < 480 || minute >= 1200 { self.cold } else { self.warm }
    }
}

struct Room { start: f32, leak: f32 }

enum Heater { Idle, Running(f32) }

// The mean squared distance from 20 degrees over a day. `gains` is (reaction, base power).
@checkpoint
func day<W: Weather>(gains: &Tensor<f32, [2]>, room: &Room, weather: &W) -> f32 {
    mut inside = room.start
    mut heater = Heater::Idle
    mut total = 0.0f32
    for minute in 0..MINUTES {
        val power = match heater {
            Heater::Idle => 0.0f32,
            Heater::Running(level) => level,
        }
        inside = inside + power * 0.05 + (weather.outside(minute) - inside) * room.leak
        val short = 20.0 - inside
        total = total + short * short
        heater = if short > 0.0 {
            Heater::Running(gains[1] + gains[0] * short)
        } else {
            Heater::Idle
        }
    }
    total / (MINUTES as f32)
}

struct Controller {
    export gains: Tensor<f32, [2]>,
    rooms: Vec<Room>,
}

impl Controller {
    @grad(wrt: [self.gains])
    func discomfort(&mut self, steady: &Steady, night: &Night) -> Tensor<f32, []> {
        mut total = 0.0f32
        for room in &self.rooms {
            total = total + day(&self.gains, room, steady) + day(&self.gains, room, night)
        }
        Tensor::scalar(total)
    }
}

func main() -> i32 {
    mut rooms: Vec<Room> = Vec::new()
    rooms.push(Room { start: 15.0, leak: 0.01 })
    rooms.push(Room { start: 18.0, leak: 0.02 })
    mut controller = Controller { gains: [0.2, 0.5], rooms: rooms }
    val steady = Steady { degrees: 8.0f32 }
    val night = Night { warm: 14.0f32, cold: 2.0f32 }

    mut first = 0.0f32
    mut last = 0.0f32
    for step in 0..60 {
        val l = controller.discomfort(&steady, &night)
        l.backward()
        last = l.item()
        if step == 0 { first = last }
        controller.gains -= controller.gains.grad() * 0.01
    }
    println("discomfort {first:.2} -> {last:.2}")
    println("reaction {controller.gains[0]:.2}, base power {controller.gains[1]:.2}")
    return (last * 10.0) as i32
}

// What three soil amendments are worth, learned from fields of different kinds. A `@no_grad`
// method looks up the soil a field lies on and lends its record, the season picks the tensor of
// how much of each amendment washes out, and the loss over all fields runs under `@checkpoint`.
// The derivative copies neither the soils nor the seasons' tensors.

enum Season { Wet, Dry }

struct Soil { acidity: f64, uptake: Tensor<f64, [3]>, name: string }

struct Field { acidity: f64, season: Season, given: Tensor<f64, [3]>, harvest: f64 }

struct Survey { soils: Vec<Soil>, washed: Tensor<f64, [3]>, kept: Tensor<f64, [3]> }

impl Survey {
    func new() -> Survey {
        mut soils: Vec<Soil> = Vec::new()
        soils.push(Soil { acidity: 5.0, uptake: [0.5, 1.0, 0.25], name: "peat" })
        soils.push(Soil { acidity: 6.5, uptake: [1.0, 0.5, 0.75], name: "loam" })
        soils.push(Soil { acidity: 8.0, uptake: [0.25, 0.75, 1.0], name: "chalk" })
        Survey { soils: soils, washed: [0.5, 1.0, 0.75], kept: [1.0, 1.0, 1.0] }
    }

    // The soil closest in acidity.
    @no_grad
    func soil(&self, acidity: f64) -> &Soil {
        mut at = 0u64
        for i in 0..self.soils.len() {
            if (self.soils[i].acidity - acidity).abs() < (self.soils[at].acidity - acidity).abs() {
                at = i
            }
        }
        &self.soils[at]
    }

    func expected(&self, worth: &Tensor<f64, [3]>, field: &Field) -> f64 {
        val soil = self.soil(field.acidity)
        val left = match field.season { Season::Wet => &self.washed, Season::Dry => &self.kept }
        (worth * &field.given * left * &soil.uptake).sum()
    }
}

@checkpoint
func squared_error(worth: &Tensor<f64, [3]>, survey: &Survey, fields: &[Field]) -> f64 {
    mut total = 0.0
    for field in fields {
        val error = survey.expected(worth, field) - field.harvest
        total += error * error
    }
    total / fields.len() as f64
}

@grad(wrt: [worth])
func loss(worth: &Tensor<f64, [3]>, survey: &Survey, fields: &[Field]) -> f64 {
    squared_error(worth, survey, fields)
}

func main() -> i32 {
    val survey = Survey::new()
    val truth: Tensor<f64, [3]> = [2.0, 1.0, 3.0]
    mut fields: Vec<Field> = Vec::new()
    for i in 0..12 {
        val season = if i % 2 == 0 { Season::Wet } else { Season::Dry }
        val given: Tensor<f64, [3]> = [(i % 3) as f64, (i % 4) as f64 * 0.5, (i % 5) as f64 * 0.5]
        mut field = Field { acidity: 4.5 + 0.35 * i as f64, season: season, given: given, harvest: 0.0 }
        field.harvest = survey.expected(&truth, &field)
        fields.push(field)
    }

    mut worth: Tensor<f64, [3]> = Tensor::zeros()
    mut last = 0.0
    for step in 0..2000 {
        val (l, g) = grad(loss(&worth, &survey, &fields))
        worth -= 0.2 * g
        last = l
    }
    println("error below 1e-9: {last < 0.000000001}")
    for i in 0..3 { println("amendment {i}: {(worth[i] - truth[i]).abs() < 0.001}") }
    for field in &fields {
        if field.harvest > 6.0 { println("{survey.soil(field.acidity).name}: {field.harvest}") }
    }
    return fields.len() as i32
}

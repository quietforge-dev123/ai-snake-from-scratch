"""Play AI Snake, optionally displaying live decisions in NeuronScope."""
import argparse
import importlib.util
from pathlib import Path
import webbrowser
import pygame as pg
import play_v2_random as player
from main import Game, DIRECTIONS


def connect(folder):
    if folder is None:
        return None
    path = folder.expanduser()
    if not (path / "neuronscope.py").is_file() or not (path / "NeuronScope.html").is_file():
        raise SystemExit("Expected neuronscope.py and NeuronScope.html in the --scope directory.")
    spec = importlib.util.spec_from_file_location("neuronscope", path / "neuronscope.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Inspector(module.snake(player.MODEL, "Snake · V2.1"))


def play(view):
    screen = pg.display.set_mode((800, 630))
    pg.display.set_caption("AI Snake")
    clock = pg.time.Clock()
    fonts = {s: pg.font.Font(None, s) for s in (20, 23, 32)}
    mint, white, muted = "#54e2ac", "#edf5ff", "#adbed2"

    def label(x,y,value,color=white,size=23):
        screen.blit(fonts[size].render(value,True,color),(x,y))

    def center(cell):
        return 10+cell[0]*20, 80+cell[1]*20

    def observe():
        # Report the same inference used for movement, without recalculating it.
        inputs, scores, winner = player.think(game)
        if view is not None:
            view.capture(inputs, [scores])
        return player.TURNS[winner]

    game = player.start()
    turn = observe()
    speed, elapsed, paused = 8, 0, True
    while True:
        dt = min(100,clock.tick(60))
        single = False
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                return
            if e.type != pg.KEYDOWN:
                continue
            k = e.key
            if k == pg.K_SPACE:
                paused = not paused
            elif k == pg.K_s:
                single = paused = True
            elif k == pg.K_UP:
                speed = min(30, speed+1)
            elif k == pg.K_DOWN:
                speed = max(1, speed-1)
            elif k == pg.K_i and view is not None:
                webbrowser.open(view.url)
            elif k in (pg.K_n, pg.K_r, pg.K_d):
                if k == pg.K_d:
                    game = Game()
                    game.status = "Playing"
                else:
                    game = player.start()
                paused, elapsed = True, 0
                turn = observe()

        if not paused:
            elapsed += dt
        if game.status == "Playing" and (single or elapsed >= 1000/speed):
            elapsed = 0
            game.step(turn)
            if game.status == "Playing":
                turn = observe()

        status = ("Paused" if paused else "Playing") if game.status == "Playing" else game.status
        screen.fill("#101827")
        label(20,23,"AI SNAKE",mint,32)
        label(208,26,f"Score  {len(game.snake)-3}       Length  {len(game.snake)}")
        label(512,26,f"{speed} moves/s",muted)
        label(671,26,status,"#ffc56e" if paused else white)
        pg.draw.rect(screen,"#1b293b",(0,70,800,500))
        for x in range(10,800,20):
            for y in range(80,570,20):
                pg.draw.circle(screen,"#364b62",(x,y),1)
        for i,pt in enumerate(game.snake):
            x,y = center(pt)
            pg.draw.rect(screen,mint if i==0 else "#2bad89",(x-9,y-9,18,18),border_radius=5)
        x,y = center(game.snake[0])
        dx,dy = DIRECTIONS[game.heading]
        for k in (-4,4):
            pg.draw.circle(screen,"#132833",(x+4*dx-k*dy,y+4*dy+k*dx),2)
        if game.food is not None:
            pg.draw.circle(screen,"#ff7889",center(game.food),9)
        label(20,592,"Space  Play / pause     S  Step     N  New game     Up / down  Speed",muted,20)
        if view is not None:
            label(563,592,"I  NeuronScope",mint,20)
        label(714,592,"Esc  Quit",muted,20)
        pg.display.flip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",type=Path,help="Directory containing neuronscope.py and NeuronScope.html")
    args = parser.parse_args()
    player.MODEL = player.load("snake_model_v21.json")
    inspector = connect(args.scope)
    pg.init()
    try:
        play(inspector)
    finally:
        pg.quit()
        if inspector is not None:
            inspector.close()

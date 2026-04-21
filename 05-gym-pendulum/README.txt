# Minimal MuJoCo + Gymnasium Pendulum (Educational)

source .venv-mujoco/bin/activate
pip install -r requirements.txt
python run_random.py --render --realtime --slowmo 2.0 --max-steps 10000
python run_pd.py    --render --realtime --slowmo 2.0 --max-steps 10000

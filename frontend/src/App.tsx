import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AppProvider } from './context/AppContext';
import { AuthProvider } from './context/AuthContext';
import { Layout } from './components/Layout';
import { RankingsPage } from './pages/RankingsPage';
import { GamesPage } from './pages/GamesPage';
import { MatchupPage } from './pages/MatchupPage';
import { BacktestPage } from './pages/BacktestPage';
import { ShadowPage } from './pages/ShadowPage';
import { LiveKalshiPage } from './pages/LiveKalshiPage';
import { TeamDetailPage } from './pages/TeamDetailPage';
import { MyBoardPage } from './pages/MyBoardPage';

export function App() {
  return (
    <BrowserRouter>
      <AppProvider>
        <AuthProvider>
          <Layout>
            <Routes>
              <Route path="/" element={<RankingsPage />} />
              <Route path="/games" element={<GamesPage />} />
              <Route path="/matchup" element={<MatchupPage />} />
              <Route path="/backtest" element={<BacktestPage />} />
              <Route path="/shadow" element={<ShadowPage />} />
              <Route path="/live" element={<LiveKalshiPage />} />
              <Route path="/team/:gender/:teamId" element={<TeamDetailPage />} />
              <Route path="/my-board" element={<MyBoardPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Layout>
        </AuthProvider>
      </AppProvider>
    </BrowserRouter>
  );
}

export default App;
